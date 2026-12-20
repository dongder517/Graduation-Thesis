"""Run this instead of paired.py in the v66 directory to add counterfactual checks."""
from pathlib import Path
import sys
import runpy
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path.cwd()))
import predict

original=predict.predict_test


def checked(model,calibrator,frame):
    pred=original(model,calibrator,frame)
    if len(frame)!=578:
        return pred
    for name in ["MTX","7-OH MTX"]:
        try:
            original(model,calibrator,frame.assign(**{name:np.zeros(len(frame))}))
        except ValueError as exc:
            assert "目标列" in str(exc)
        else:
            raise AssertionError("label accepted")
    # Preserve only treatment-level grouping. Reassign every individual key, event index,
    # start, and query stamp. Actual elapsed time and infusion features remain fixed.
    rng=np.random.default_rng(564)
    anonymized=frame.copy().reset_index(drop=True)
    anonymized["ID2"]=rng.permutation(len(frame))
    groups,inv=np.unique(frame.group_id,return_inverse=True)
    anonymized["group_id"]=rng.permutation(len(groups))[inv]+50000
    for key in ["start","stamp"]:
        anonymized[key]=anonymized[key].iloc[::-1].to_numpy()
    np.testing.assert_array_equal(pred,original(model,calibrator,anonymized))
    # Split all 578 queries into unrelated batches so that previous samples, even from
    # this course, do not determine the output. Hold the fold's normalization fixed.
    order=rng.permutation(len(pred))
    for part in np.array_split(order,5):
        np.testing.assert_allclose(pred[part],original(model,calibrator,anonymized.iloc[part]),
                                   rtol=2e-5,atol=1e-9)
    print("PASS all 578 predictions: remapped keys and time stamps, sub-batches, both labels refused",flush=True)
    return pred


if __name__=="__main__":
    target=Path(__file__).resolve().parents[1]/"v51"/"paired.py"
    with patch.object(predict,"predict_test",checked):
        runpy.run_path(str(target),run_name="__main__")
