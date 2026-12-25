"""Reproduce held-out trends and test dose proportionality without fixed-test labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v67"))
from validation import (np,pd,load,splits,stats,dp,train,predict,ProcessPoolExecutor,patch)


def job(item):
    i,raw,query,b=item
    assert "MTX" not in query and set(raw.ID2).isdisjoint(query.ID2)
    with patch.object(pd,"read_csv",side_effect=AssertionError("no fold file access")):
        train.set_seed(42+i)
        f,g=dp.split_and_normalize(raw,query)
        m=train.fit_base(f)
        pred=predict.predict_test(m,g)
        scaled=query.copy()
        dose=scaled.filter(regex="^AMT_").columns
        scaled[dose]=scaled[dose]*1.25
        g2=dp.split_and_normalize(raw,scaled)[1]
        change=predict.predict_test(m,g2)/(1.25*pred)
        return b,pred,change


if __name__=="__main__":
    d=load()
    jobs=[(i,d.iloc[a],d.iloc[b].drop(columns="MTX"),b) for i,(a,b) in enumerate(splits(d)[:5])]
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(job,jobs))
    pos,p,ratio=[np.concatenate(a) for a in zip(*result)]
    assert len(np.unique(pos))==len(d)
    y=d.MTX.to_numpy()[pos]
    t=d.TAD.to_numpy()[pos]
    print("dose",np.quantile(abs(ratio-1),[.5,.95,1]))
    print("metrics",stats(y,p))
    for l,h in [(-1,6),(6,15),(15,21),(21,84),(84,np.inf)]:
        k=(t>l)&(t<=h)
        r=p[k]/y[k]
        print("bin",h,k.sum(),"p/y",np.round(np.quantile(r,[.1,.5,.9]),5),"p-y",round(np.mean(p[k]-y[k]),6),
              "log_sd",round(np.log(r).std(),5),"over2",sum(r>=2),"under_half",sum(r<=.5))
