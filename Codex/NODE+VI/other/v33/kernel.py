"""Patient-correlated kernel fits. Recompute v32 in development from v25 cache."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v32"))
from offset import base
from regimen import build,read,load_and_clean_data,split_and_normalize,np,ProcessPoolExecutor,report
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from scipy.linalg import solve
COLS=["Cr","Age","BW","Gender","ALB","BUN","eGFR1","dose_bsa","duration_TOTAL","fraction",
      "hour","course","dose_ratio","cr_ratio","NEUT","HCT","BMI","ALT","AST","TP"]


def design(x):
    z=x[COLS].astype(float).copy()
    for key in z:
        if key not in ("Age","Gender","fraction","hour"):
            z[key]=np.log(z[key].clip(lower=.01))
    z["deviation"]=x.log_pk-np.log(x.AMT_TOTAL/30)+.25*(x.TAD+x.duration_TOTAL*.5)
    z["time"]=x.TAD
    return z


def study(job):
    d,i=job
    a,b,x,v,p,q=read(i)
    tr,va=split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
    t=v.TAD.to_numpy()
    _,out=base(job)
    g=np.clip((t-6)/2,0,1)*np.clip((18-t)/3,0,1)
    out*=np.exp(-.075*(v.fraction.to_numpy()==1)*g)
    res={"v32":out}
    z,u=build(tr,x,p)
    w,l=build(va,v,q)
    e=x.TAD.between(3,19).to_numpy()
    h=g>0
    s=StandardScaler().fit(design(z.loc[e]))
    def gen(v):
        a=s.transform(design(v)).clip(-3,3)
        return np.column_stack([a,a*((v.TAD.to_numpy()[:,None]-10)/7)])
    A=gen(z.loc[e])
    B=gen(w.loc[h])
    y=np.log(tr.MTX.to_numpy()[e]/u[e]).clip(-1.5,1.5)
    pid=tr.ID2.to_numpy()[e]
    person=(pid[None,:]==pid[:,None]).astype(float)
    scale=np.eye(len(y))
    for gamma in (.35,1.):
        K=rbf_kernel(A,gamma=gamma/A.shape[1])
        L=rbf_kernel(B,A,gamma=gamma/A.shape[1])
        for var in (0.,.25,.5):
            for penalty in (.25,1.):
                r=solve(K+penalty*((1-var)*scale+var*person),y,assume_a="pos")
                pred=out.copy()
                pred[h]=l[h]*np.exp(L@r+.12)
                res[gamma,var,penalty]=out+.5*g*(pred-out)
    return b,res


if __name__=="__main__":
    d,_=load_and_clean_data()
    t,y=d.TAD.to_numpy(),d.MTX.to_numpy()
    with ProcessPoolExecutor(3) as pool:
        scores=list(pool.map(study,[(d,i) for i in range(5)]))
    for key in scores[0][1]:
        p=np.empty(len(y))
        for b,v in scores:
            p[b]=v[key]
        print(key,end=" ")
        report(y,t,p)
        if key=="v32":
            for lo,hi in [(3,18),(6,15)]:
                f=(t>lo)&(t<=hi)
                frame=d.loc[f,["ID2","group_id"]].copy()
                frame["r"]=np.log(y[f]/p[f])
                r=frame.groupby(["ID2","group_id"]).r.mean()
                print(lo,hi,len(r),r.corr(r.groupby(level=0).shift(1)))
