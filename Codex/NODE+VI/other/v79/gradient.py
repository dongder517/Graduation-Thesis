"""Central differences for the mixed decision loss, independent of PK gradients."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from train import decision_loss
import numpy as np
from scipy.optimize._numdiff import approx_derivative
rng=np.random.default_rng(42)
x=rng.uniform(0.,1.,(80,11))
b=rng.normal(0.,.15,11)
p=rng.uniform(-6,6,80)
y=np.exp(p+rng.normal(0.,1.,80))
w=rng.lognormal(size=80)
def objective(v):
    return decision_loss(v,p,x,y,w)
actual=objective(b)[1]
expected=approx_derivative(lambda v:objective(v)[0],b,method="3-point")
np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-6)
print("PASS decision gradient",np.max(abs(actual-expected)))
