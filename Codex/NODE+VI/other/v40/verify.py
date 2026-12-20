"""Numerical integration against the analytic lognormal action and CatBoost representation."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from scipy.special import ndtr
from catboost import CatBoostRegressor


def check():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(200,3))
    y=2*x[:,0]+rng.normal(size=len(x))
    m=CatBoostRegressor(iterations=10,loss_function="RMSEWithUncertainty",allow_writing_files=False,
                        verbose=False,thread_count=1).fit(x,y)
    mu,l=m.predict(x,prediction_type="RawFormulaVal").T
    pred=m.predict(x,prediction_type="RMSEWithUncertainty")
    np.testing.assert_allclose(pred[:,0],mu)
    np.testing.assert_allclose(pred[:,1],np.exp(2*l))
    errs=[]
    for s in (.2,.8,2.):
        for d in (0,-.5*s*s,-s*s):
            exact=np.exp(d+.5*s*s)*(2*ndtr((d+s*s)/s)-1)+1-2*ndtr(d/s)
            ref=quad(lambda u: abs(np.exp(d-s*u)-1)*norm.pdf(u),-15,15,points=[d/s])[0]
            errs.append(abs(ref-exact))
    assert max(errs)<1e-8
    print("PASS log variance, APE integration",max(errs))


if __name__=="__main__":
    check()
