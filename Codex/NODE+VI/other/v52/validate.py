"""Run from v52. Independent agreement check plus profiling by predicted scale."""
from repeat import load, read, sets, np, pd, ProcessPoolExecutor, ResidualCalibrator, predict, patch
from risk import mid, gamma, gate, ensembles, stats


def fold(job):
    d,i=job
    tr,b,x,v,p,q,base=read(d,i)
    y=tr.MTX.to_numpy()
    c=ResidualCalibrator().fit(x,np.log(y/p),tr.ID2,tr.group_id,y)
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        actual=predict.predict_test(None,c,v)
    h=mid(v)
    np.testing.assert_array_equal(base[~h],actual[~h])
    e=x.TAD.between(4,18).to_numpy()
    a,u=[gamma(x.loc[e],v.loc[h],y[e],name)-base[h] for name in ("dose","prior")]
    step=np.where(a*u>0,np.sign(a)*np.minimum(abs(a),abs(u)),0.)
    reference=base[h]+.5*gate(v.TAD.to_numpy()[h])*step
    np.testing.assert_allclose(actual[h],reference,rtol=1e-12)
    return b[h],{"v49":base[h],"v52":actual[h]}


if __name__=="__main__":
    d=load()
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(fold,[(d,i) for i in range(28)]))
    f,groups,avg,(future,ahead)=ensembles(d,results)
    for frame,out in [(f,avg),(future,ahead)]:
        y=frame.MTX.to_numpy()
        base=out["v49"]
        print("PASS",len(y),stats(y,out["v52"]))
        for key,mask in [("lower",out["v52"]<base),("higher",out["v52"]>base),("same",out["v52"]==base)]:
            print(key,mask.sum(),np.sum((base-y)[mask]**2-(out["v52"]-y)[mask]**2))
