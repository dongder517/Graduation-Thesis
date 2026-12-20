"""Use v25 physical-row guard. Freeze the embedded v28 baseline before scoring."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v25")]
import full_audit as guard
import numpy as np
import pandas as pd
import main
import predict

reference=[]


def job(args):
    forecasts=[]
    def both(model,calibrator,frame):
        x,v=predict.residual_inputs(model,frame)
        t=x.TAD.to_numpy()
        z=x.drop(columns=["alt"]+predict._cfg["history"][0])
        v=v*calibrator.predict(z)
        m=np.clip((t-21)/6,0,1)*np.clip((54-t)/6,0,1)
        l=np.clip((t-84)/24,0,1)
        forecasts.append(v*np.exp(.10*m-.60*l))
        return predict.predict_test(model,calibrator,frame)
    with patch.object(main,"predict_test",both):
        result=guard.guarded_job(args)
    assert len(forecasts)==2 and forecasts[1].shape==result[2].shape
    return result,forecasts[1]


class Pool(main.ProcessPoolExecutor):
    def map(self,fn,jobs,**kw):
        for result,base in super().map(fn,jobs,**kw):
            guard.completed.append(result[2].copy())
            reference.append(base)
            yield result


def compare(frame,y,p):
    baseline=np.mean(reference,axis=0)
    assert len(reference)==5 and guard.reads==[5478,578]
    np.testing.assert_array_equal(p,np.mean(guard.completed,axis=0))
    assert np.array_equal(frame.index,guard.manifest.iloc[:,0])
    _,j=np.unique(frame.ID2,return_inverse=True)
    sq=lambda a:(a-y)**2
    hit=lambda a:((a/y>.5)&(a/y<2)).astype(int)
    ape=lambda a:100*abs(a/y-1)
    den=np.sum((y-y.mean())**2)
    sse=sq(p).sum()
    print("PASS full run",guard.reads,"R2",1-sse/den,"SSE",sse,"gap",sse-.2*den,
          "twofold",hit(p).sum(),"MAPE",ape(p).mean())
    print("v28",sq(baseline).sum(),hit(baseline).sum(),ape(baseline).mean())
    assert abs(sq(baseline).sum()-33009.32314)<.01 and hit(baseline).sum()==321
    ix=np.random.default_rng(42).integers(76,size=(5000,76))
    agg=lambda a:np.bincount(j,weights=a)[ix].sum(1)
    n=agg(np.ones_like(y))
    delta=sq(baseline)-sq(p)
    for key,a in [("R2",agg(delta)/(agg(y*y)-agg(y)**2/n)),
                  ("hit %",100*agg(hit(p)-hit(baseline))/n),
                  ("MAPE",agg(ape(p)-ape(baseline))/n)]:
        print(key,"paired percentiles",np.percentile(a,[2.5,97.5]))
    t=frame.TAD.to_numpy()
    for mask in [t<=6,(t>6)&(t<=15),(t>15)&(t<=21),(t>21)&(t<=84),t>84]:
        print(mask.sum(),"SSE saved",delta[mask].sum(),"hit change",(hit(p)-hit(baseline))[mask].sum())
    print("patients better, largest gain",sum(np.bincount(j,weights=delta)>0),max(np.bincount(j,weights=delta)))


if __name__=="__main__":
    with patch.object(pd,"read_csv",guard.guarded_read),patch.object(main,"run_fold",job), \
         patch.object(main,"ProcessPoolExecutor",Pool),patch.object(main,"observation_targets",guard.guarded_targets):
        compare(*main.run_experiment(workers=4))
