"""Verify the discrete decision against independent, loop-based loss enumeration."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from model import ResidualCalibrator
from unittest.mock import Mock
import numpy as np


if __name__=="__main__":
    rng=np.random.default_rng(42)
    outputs=rng.normal(.5,.4,size=(25,40))
    model=ResidualCalibrator()
    model.actions=np.exp(np.linspace(-6,4,41))
    model.reward=6
    model.late=Mock()
    model.late.predict.return_value=outputs
    ref=[]
    for row in outputs:
        cdf=[0]+sorted(max(0,min(float(a),1)) for a in row)+[1]
        w=np.diff(cdf)
        assert np.all(w>=0) and abs(sum(w)-1)<1e-12
        def loss(p):
            return sum(float(weight)*(abs(p/y-1)-6*int(.5<p/y<2)) for weight,y in zip(w,model.actions))
        ref.append(min(model.actions,key=loss))
    np.testing.assert_array_equal(model.late_action(None),ref)
    print("PASS conditional expected loss on 25 nonmonotone grids")
