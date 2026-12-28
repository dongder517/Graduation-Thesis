"""受控模拟。已知恒速二室，已知误差。只比较两个采样设计，不读取任何临床输入。"""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

def curve(x, t):
    cl,v1,v2,q=np.exp(x)
    k,u,v=cl/v1,q/v1,q/v2
    a=(k+u+v+np.sqrt((k+u+v)**2-4*k*v))/2
    b=k*v/a
    w=(a-v)/(a-b)
    def mode(rate):
        return -np.expm1(-rate*3)/(rate*3)*np.exp(-rate*t)
    return np.log(6000*(w*mode(a)+(1-w)*mode(b))/v1)

def solve():
    truth=np.log([4.52,18.4,2.18,.063])
    axes=np.eye(4)
    rng=np.random.default_rng(123)
    records=[]
    for label,hours in [('sparse',[12,24,48,72]),('dense',[0,3,6,8,12,24,48,72])]:
        t=np.array(hours)
        j=np.stack([(curve(truth+h*1e-5,t)-curve(truth-h*1e-5,t))/2e-5 for h in axes],axis=1)
        s=np.linalg.svd(j,compute_uv=False)
        noise=rng.normal(0,0.1,(80,len(t)))
        fitted=[]
        hits=0
        for err in noise:
            y=curve(truth,t)+err
            r=least_squares(lambda x:curve(x,t)-y,truth+rng.normal(0,.2,4),
                            bounds=(truth-np.log(10),truth+np.log(10)),max_nfev=2000)
            assert r.success
            hits+=int(np.any(r.active_mask))
            fitted.append(r.x-truth)
        e=np.array(fitted)
        errs=np.column_stack([e,(e[:,3]-e[:,2]),(e[:,3]+e[:,2])/2])
        records.append(dict(design=label,draws=len(e),boundary=hits,condition=s[0]/s[-1],
                           **dict(zip(['CL','V1','V2','Q','k21','mean_log'],np.median(abs(errs),axis=0)))))
    with Path(__file__).with_name('模拟恢复.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

if __name__=='__main__':
    solve()
