"""Independent checks of v51 Gamma objective, scale, gate and frozen outside rows."""
from development import np, pd, load, data, predict, patch, ResidualCalibrator, ProcessPoolExecutor
from candidates import fold as screen, mid
from sklearn._loss.loss import HalfGammaLoss,HalfPoissonLoss


def verify(job):
    d,i=job
    tr,b,x,v,p,q,base=data(d,i)
    y=tr.MTX.to_numpy()
    model=ResidualCalibrator().fit(x,np.log(y/p),tr.ID2,tr.group_id,y)
    with patch.object(predict,"residual_inputs",return_value=(v,q)):
        out=predict.predict_test(None,model,v)
    np.testing.assert_array_equal(out[~mid(v)],base[~mid(v)])
    _,ablation=screen(job)
    ref=ablation["dose","core","gamma",.5]
    np.testing.assert_allclose(out,ref,rtol=1e-12)
    return np.max(abs(out-ref))


if __name__=="__main__":
    y=np.array([.005,.1,1.,12.,300.])
    f=np.array([.02,.2,3.,21.,150.])
    for objective,g,h in ((HalfGammaLoss(),1-y/f,y/f),(HalfPoissonLoss(),f-y,f)):
        grad,hess=objective.gradient_hessian(y,np.log(f),n_threads=1)
        np.testing.assert_allclose(grad,g)
        np.testing.assert_allclose(hess,h)
    print("PASS Gamma and Poisson derivatives")
    d=load()
    with ProcessPoolExecutor(4) as pool:
        diffs=list(pool.map(verify,[(d,i) for i in range(8)]))
    print("PASS eight validation splits, maximum difference",max(diffs))
