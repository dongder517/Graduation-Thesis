"""Check what is removed and retained by the exposure-level marginal average."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from predict import time_grid,residual_curves
class Example:
    def predict(self,arr):
        return np.log1p(arr[:,-1])*(1+arr[:,0]) + arr[:,1]
x=np.array([[-1.,1.],[0.,-2.],[1.,1.]])
g=residual_curves(Example(),x)
np.testing.assert_allclose(g.mean(0),time_grid(),rtol=1e-6,atol=1e-7)
center=g-g.mean(0)
np.testing.assert_allclose(center.mean(0),0.,atol=1e-12)
np.testing.assert_allclose(center[0]-center[1],g[0]-g[1],atol=1e-12)
print("PASS centering and contrasts")
