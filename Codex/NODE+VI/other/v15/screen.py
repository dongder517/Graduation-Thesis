"""Development-only comparison using v10 dev-cache. No test targets."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/v15/代码实现15"))
import pandas as pd
import numpy as np
from data_process import load_and_clean_data, split_and_normalize
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

d,_=load_and_clean_data()
y,t=d.MTX.to_numpy(),d.TAD.to_numpy()
change=["Cr","BUN","ALB","TP","HCT","HGB","BW","ALT","AST","PLT"]
dyn=[k+name for name in change for k in ("first_","last_")]+["days"]
cols=["Cr","BUN","Age","Gender","BW","HCT","ALB","TP","BMI","eGFR1","ALT","AST",
      "dose_bsa","duration_TOTAL","rate","fraction","hour","TAD","course","dose_ratio","cr_ratio"]
out={}
for i in range(5):
    cache=np.load(ROOT/f"other/v10/dev{i}.npz")
    a,b=cache["a"],cache["b"]
    u,v,_=split_and_normalize(d.iloc[a],d.iloc[b],d.iloc[b])
    pred=cache["risk24"]
    out.setdefault("v8",np.zeros(len(y)))[b]=pred
    for zone in ("early","late"):
        early=zone=="early"
        sel=u.TAD.between(3,19) if early else u.TAD.gt(21)
        gate=np.clip((t[b]-4)/3,0,1)*np.clip((20-t[b])/4,0,1) if early else (t[b]>21).astype(float)
        offset=.13 if early else -.25
        for subset,extra in [("current",[]),("renal",dyn[:10]+["days"]),("full",dyn)]:
            def design(f,p):
                z=f[cols+extra].copy()
                z["log_pk"]=np.log(p)
                return z
            x=design(u,cache["ptr"])
            q=design(v,cache["pva"])
            target=np.log(y[a]/cache["ptr"])[sel].clip(-1.6,1.6)
            for method in ("ridge","tree"):
                if method=="ridge":
                    scaler=StandardScaler().fit(x.loc[sel])
                    def z(xx):
                        zz=scaler.transform(xx).clip(-3,3)
                        return np.c_[zz,zz*((xx.TAD.to_numpy()[:,None]-10)/6)] if early else zz
                    f=Ridge(alpha=150.).fit(z(x.loc[sel]),target).predict(z(q))
                else:
                    f=HistGradientBoostingRegressor(loss="absolute_error",max_leaf_nodes=8,learning_rate=.06,max_iter=80,l2_regularization=8,random_state=42,early_stopping=False).fit(x.loc[sel],target).predict(q)
                new=cache["pva"]*np.exp(f+offset)
                out.setdefault(zone+subset+method,np.zeros(len(y)))[b]=pred+gate*(new-pred)
early=np.clip((t-6)/2,0,1)*np.clip((18-t)/3,0,1)
middle=np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)
late=np.clip((t-84)/24,0,1)
for k,p in out.items():
    p=p*np.exp(-.08*early+.05*middle-.6*late)
    h=(t>6)&(t<=15)
    r=p/y
    print(k,*(round(float(z),6) for z in [r2_score(y,p),r2_score(y[h],p[h]),100*np.mean((r>.5)&(r<2)),np.mean(abs(r-1))*100]))
for a,b in [("earlyfulltree","earlyrenalridge"),("earlyfulltree","v8"),("earlyrenalridge","v8")]:
    p=(out[a]+out[b])*.5*np.exp(-.08*early+.05*middle-.6*late)
    h=(t>6)&(t<=15)
    r=p/y
    print(a,b,*(round(float(z),6) for z in [r2_score(y,p),r2_score(y[h],p[h]),100*np.mean((r>.5)&(r<2)),np.mean(abs(r-1))*100]))
