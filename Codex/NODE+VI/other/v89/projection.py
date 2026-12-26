"""Independent checks of the projection used for conditional log trajectories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from predict import project
import numpy as np
from scipy.optimize import minimize
r=np.random.default_rng(42).normal(size=(10,12))
v=project(r)
assert not (np.diff(v,axis=1)>0.).any()
np.testing.assert_allclose(v+1.3,project(r+1.3),atol=1e-12)
np.testing.assert_allclose(project(v),v,atol=1e-12)
for a,b in zip(r,v):
    sol=minimize(lambda z:np.sum((z-a)**2),np.zeros_like(a),method="SLSQP",
                 constraints=[{"type":"ineq","fun":lambda z:-np.diff(z)}],tol=1e-10)
    assert sol.success
    np.testing.assert_allclose(sol.x,b,atol=1e-5)
print("PASS PAVA objective, location and idempotence")
