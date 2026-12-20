"""Late conditional distribution. Run from NODE+VI after v10 development cache generation."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/v10/代码实现10"))
from data_process import load_and_clean_data, split_and_normalize, features, time_features,labs
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
import numpy as np


def design(f,p):
    x=f[features+time_features+labs+["TAD","fraction","rate","hour","course","dose_bsa","dose_ratio","cr_ratio"]]
    return x.assign(log_pk=np.log(p))


def mass(x,y,q,leaf,weight):
    x=x.to_numpy()
    q=q.to_numpy()
    forest=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=leaf,max_features=.75,random_state=42)
    forest.fit(x,np.log(y),sample_weight=weight)
    grid=np.arange(-8.,5.01,.1)
    def bins(y):
        return np.rint((np.log(y)+8)*10).astype(int).clip(0,len(grid)-1)
    out=np.zeros((len(q),len(grid)))
    j=bins(y)
    for tree in forest.estimators_:
        a=tree.apply(x)
        b=tree.apply(q)
        count=np.zeros((tree.tree_.node_count,len(grid)))
        np.add.at(count,(a,j),weight)
        out+=count[b]/count[b].sum(1,keepdims=True)
    return grid,out/len(forest.estimators_)


def action(grid,mass,penalty):
    ratio=np.exp(grid[None,:]-grid[:,None])
    loss=abs(ratio-1)-penalty*((ratio>.5)&(ratio<2))
    return np.exp(grid[np.argmin(mass@loss,axis=1)])


if __name__=="__main__":
    d,_=load_and_clean_data()
    y=d.MTX.to_numpy()
    t=d.TAD.to_numpy()
    pred={}
    for i in range(5):
        c=np.load(ROOT/f"other/v10/dev{i}.npz")
        a,b=c["a"],c["b"]
        u,v,_=split_and_normalize(d.iloc[a],d.iloc[b],d.iloc[b])
        e=(t[a]>21); j=(t[b]>21)
        x=design(u,c["ptr"]).loc[e]
        q=design(v,c["pva"]).loc[j]
        base=c["risk24"]
        pred.setdefault("v8",np.empty(len(y)))[b]=base
        freq=u.groupby("group_id").TAD.transform("size").to_numpy()[e]
        for leaf in [12]:
            for power in [1.]:
                for relative in [False,True]:
                    f=c["ptr"][e] if relative else 1.
                    h=c["pva"][j] if relative else 1.
                    grid,m=mass(x,y[a][e]/f,q,leaf,freq**(-power))
                    for penalty in [3.,8.,15.]:
                        p=base.copy()
                        p[j]=h*action(grid,m,penalty)
                        pred.setdefault((relative,penalty),np.empty(len(y)))[b]=p
                    p=base.copy()
                    p[j]=h*np.where(t[b][j]>84,action(grid,m,1.),action(grid,m,8.))
                    pred.setdefault((relative,"time"),np.empty(len(y)))[b]=p
    for k,p in pred.items():
        for mix in (1.,.5):
            f=pred["v8"]**(1-mix)*p**mix
            r=f/y
            print(k,mix,round(r2_score(y,f),6),round(((r>.5)&(r<2)).mean()*100,4),round(np.abs(r-1).mean()*100,4))
