"""Run in v51, v52 or v53. Freeze a paired v49 reference inside the audited run."""
import sys
import importlib.util
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(HERE.parent/"v25")]
import full_audit as guard
import main
import predict

REF=HERE.parents[1]/"code"/"v49"/"代码实现49"
source=importlib.util.spec_from_file_location("predict49",REF/"predict.py")
baseline=importlib.util.module_from_spec(source)
source.loader.exec_module(baseline)
paired=[]


def job(args):
    reference=[]
    def both(m,c,f):
        assert not set(f)&{"MTX","7-OH MTX"}
        b=baseline.predict_test(m,c,f)
        pred=predict.predict_test(m,c,f)
        outside=~f.TAD.between(6,15,inclusive="neither").to_numpy()
        np.testing.assert_array_equal(pred[outside],b[outside])
        reference.append(b)
        return pred
    with patch.object(main,"predict_test",both):
        result=guard.guarded_job(args)
    assert len(reference)==2
    return result,reference


class Pool(main.ProcessPoolExecutor):
    def map(self,fn,jobs,**kw):
        for result,ref in super().map(fn,jobs,**kw):
            guard.completed.append(result[2].copy())
            paired.append((result[0],result[1],*ref))
            yield result


def score(y,p):
    ratio=p/y
    return np.array([r2_score(y,p),np.sqrt(np.mean((p-y)**2)),np.sum((ratio>.5)&(ratio<2)),
                     100*np.mean(abs(ratio-1)),np.sum((p-y)**2)])


def describe(frame,y,p,v,label):
    mid=frame.TAD.between(6,15,inclusive="right").to_numpy()
    print(label,"R2 RMSE hits MAPE SSE")
    for name,m in [("all",np.ones(len(y),dtype=bool)),("middle",mid)]:
        print(name,"n",m.sum(),"patients",frame.ID2[m].nunique())
        for key,q in [("v49",v),("model",p)]:
            print(key,*np.round(score(y[m],q[m]),8))
        diff=(y-v)**2-(y-p)**2
        _,j=np.unique(frame.ID2.to_numpy()[m],return_inverse=True)
        reduction=np.bincount(j,weights=diff[m])
        ix=np.random.default_rng(42).integers(len(reduction),size=(5000,len(reduction)))
        agg=lambda z:np.bincount(j,weights=z[m])[ix].sum(1)
        n=agg(np.ones_like(y))
        sst=agg(y*y)-agg(y)**2/n
        hit=lambda z:((z/y>.5)&(z/y<2)).astype(float)
        for field,a in [("R2",agg(diff)/sst),("2-Fold pp",100*agg(hit(p)-hit(v))/n),
                        ("MAPE pp",100*agg(abs(p/y-1)-abs(v/y-1))/n)]:
            print(field,"paired 95%",np.round(np.percentile(a,[2.5,97.5]),6))
        print("patient SSE gains",sum(reduction>0),sum(reduction<0),"total",reduction.sum(),
              "leave one out range",np.round([reduction.sum()-max(reduction),reduction.sum()-min(reduction)],3))
    np.testing.assert_array_equal(p[~mid],v[~mid])
    for a,b in [(6,9),(9,12),(12,15)]:
        m=frame.TAD.between(a,b,inclusive="right").to_numpy()
        print(a,b,m.sum(),"baseline SSE",np.sum((v[m]-y[m])**2),"saved",diff[m].sum())


if __name__=="__main__":
    for name in ("data_process.py","main.py","evaluate.py","train.py"):
        assert Path(name).read_bytes()==(REF/name).read_bytes()
    frames=[]
    def inputs():
        dev,test=guard.dp.load_and_clean_data()
        frames.append(dev)
        return dev,test
    with patch.object(main,"load_and_clean_data",inputs), patch.object(pd,"read_csv",guard.guarded_read),patch.object(main,"run_fold",job), \
         patch.object(main,"ProcessPoolExecutor",Pool),patch.object(main,"observation_targets",guard.guarded_targets):
        frame,y,p=main.run_experiment(workers=4)
    dev,=frames
    assert len(paired)==5 and guard.reads==[5478,578]
    np.testing.assert_array_equal(p,np.mean(guard.completed,axis=0))
    np.testing.assert_array_equal(frame.index,guard.manifest.iloc[:,0])
    external=np.mean([e for _,_,_,e in paired],axis=0)
    v=np.full(len(dev),np.nan)
    oof=v.copy()
    for b,out,ref,_ in paired:
        v[b]=ref
        oof[b]=out
    assert np.isfinite(v).all() and np.isfinite(oof).all()
    np.testing.assert_allclose(score(y,external)[[0,2,3,4]],[.78313223096,320,65.46704084,32158.15856445],rtol=1e-8)
    describe(dev,dev.MTX.to_numpy(),oof,v,"OOF")
    describe(frame,y,p,external,"test")
    sse=((p-y)**2).sum()
    print("PASS",guard.reads,"SSE",sse,"gap",sse-.2*((y-y.mean())**2).sum())
