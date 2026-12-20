"""Run from v34. Hold splits, normalizers and calibration fixed. Never score external labels."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v34")]
from ablation import assess,build,read,patch
import main,train,predict,model,data_process
import numpy as np
import pandas as pd
import torch
import importlib
from concurrent.futures import ProcessPoolExecutor


def earlier(version):
    prev={name:sys.modules.pop(name) for name in ("data_process","train","model","predict")}
    sys.path.insert(0,str(Path.cwd().parents[1]/f"v{version}"/f"代码实现{version}"))
    try:
        old=importlib.import_module("train")
    finally:
        sys.path.pop(0)
        sys.modules.update(prev)
    return old


def run(job):
    version,i,d=job
    old=earlier(version)
    a,b,x,v,p,q=read(i)
    def fit(frame):
        ts=data_process.create_dataset_tensors(frame)
        net=old.train_phase1(ts)
        if version==8:
            return old.train_phase2(net,ts)
        ind=torch.tensor(pd.factorize(frame.drop_duplicates("group_id").ID2)[0])
        return old.train_phase2(net,ts,ind)
    with patch.object(pd,"read_csv",side_effect=AssertionError("No CSV in fold")), \
         patch.object(train,"fit_base",fit),patch.object(predict,"prior_mean",old.prior_mean):
        ids,pred,ext=main.run_fold((i,d,a,b,d.iloc[b].drop(columns="MTX"),True))
    assert ext is None and np.array_equal(ids,b)
    out={version:pred}
    if version==8:
        tr,va=data_process.split_and_normalize(d.iloc[a],d.iloc[b].drop(columns="MTX"))
        z,u=build(tr,x,p)
        w,l=build(va,v,q)
        c=model.ResidualCalibrator().fit(z.drop(columns=["sd","sd_gfr"]),
                                        np.log(tr.MTX.to_numpy()/u),tr.ID2,tr.group_id)
        with patch.object(predict,"residual_inputs",return_value=(w.drop(columns=["sd","sd_gfr"]),l)):
            out[23]=predict.predict_test(None,c,w)
    print(version,i,flush=True)
    return i,b,out


if __name__=="__main__":
    data,_=data_process.load_and_clean_data()
    results=[(read(i)[1],{}) for i in range(5)]
    with ProcessPoolExecutor(4) as pool:
        for i,b,v in pool.map(run,[(ver,i,data) for ver in (8,21) for i in range(5)]):
            results[i][1].update(v)
    for b,r in results:
        r["three"]=(r[8]+r[21]+r[23])/3
        r["two"]=(r[8]+r[23])/2
    assess(data,results)
    t,y=data.TAD.to_numpy(),data.MTX.to_numpy()
    for key in results[0][1]:
        p=np.empty(len(y))
        for b,v in results:
            p[b]=v[key]
        print(key,"SSE",*[round(np.sum((y[m]-p[m])**2),1) for m in
                           [t<=6,(t>6)&(t<=15),(t>15)&(t<=21),t>21]])
