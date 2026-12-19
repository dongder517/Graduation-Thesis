"""Run from code/v3/代码实现 with python ../../../other/v3/audit.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
import torch
from scipy.linalg import expm
from sklearn.model_selection import GroupKFold

from data_process import SEED, create_dataset_tensors, load_and_clean_data, split_and_normalize
from model import DifferentiableTwoCompSolver
from predict import predict_test, predict_history
from train import set_seed, train_phase1, train_phase2


def check_ode():
    p = torch.tensor([[[5., 18., 3., .3]], [[8., 25., 5., .11]]], dtype=torch.double).log().requires_grad_()
    segments = torch.tensor([[[2500., .5, 3.], [8000., 3., 0]], [[15000., 2., 0], [0., 0., 0.]]],
                            dtype=torch.double)
    idx = torch.tensor([0, 1, 1, 0, 0, 1])
    tad = torch.tensor([0., 0., 8., 9., 40., 120.], dtype=torch.double)
    solver = DifferentiableTwoCompSolver()
    ref = []
    for i, t in zip(idx, tad):
        cl, v1, v2, q = p.detach().exp().numpy()[i, 0]
        matrix = np.array([[-(cl+q)/v1, q/v2, 0], [q/v1, -q/v2, 0], [0., 0., 0]])
        c = 0
        for amt, d, lag in segments[i].numpy():
            if d:
                matrix[0, 2] = amt / d
                c += (expm(matrix[:2, :2] * (t.item()+lag)) @ expm(matrix*d)[:2, 2])[0] / v1
        ref.append(c)
    actual = solver(p, segments, idx, tad).detach().numpy().flatten()
    np.testing.assert_allclose(actual, ref, rtol=1e-9)
    print("ODE max abs", max(abs(actual-ref)))
    assert torch.autograd.gradcheck(solver, (p, segments, idx, tad))


def check_inputs():
    set_seed(SEED)
    data, test = load_and_clean_data()
    assert len(test) == 578 and len(data) == 5478 and not set(test.ID2) & set(data.ID2)
    a, b = next(GroupKFold(5, shuffle=True, random_state=42).split(data, groups=data.ID2))
    frames = split_and_normalize(data.iloc[a], data.iloc[b], test)
    changed = test.assign(MTX=-999.)
    altered = split_and_normalize(data.iloc[a], data.iloc[b], changed)
    for j in range(2):
        pd.testing.assert_frame_equal(frames[j], altered[j])
    train = create_dataset_tensors(frames[0])
    model = train_phase2(train_phase1(train), train)

    def predict(frame):
        return predict_test(model, create_dataset_tensors(frame)[0]).numpy()

    frame = frames[2]
    cold = predict(frame)
    np.testing.assert_array_equal(cold, predict(altered[2]))
    np.testing.assert_allclose(cold, predict(frame.iloc[::-1])[::-1], rtol=2e-5)
    for i in range(0, len(frame), 37):
        np.testing.assert_allclose(cold[i], predict(frame.iloc[[i]])[0], rtol=2e-5)
    hist = predict_history(frame, cold)
    # 用直接过滤的独立实现逐点核对时间边界，不使用 group_id 前后顺序。
    rows = frame.assign(early=frame.TAD <= 18, error=np.log(frame.MTX/cold).clip(-1.2, 1.2))
    courses = rows.groupby(["ID2", "group_id", "early"], as_index=False).agg(
        stamp=("stamp", "max"), error=("error", "mean"))
    for i, row in enumerate(rows.itertuples()):
        past = courses.loc[(courses.ID2 == row.ID2) & (courses.group_id != row.group_id) &
                           (courses.early == row.early) &
                           (courses.stamp <= row.start - pd.Timedelta(hours=24))]
        expected = cold[i] * np.exp(past.error.sum() / (1.5 + len(past)))
        np.testing.assert_allclose(hist[i], expected, rtol=1e-6)
    for _, patient in frame.groupby("ID2"):
        for gid in patient.group_id.unique():
            perturbed = patient.copy()
            perturbed.loc[patient.group_id >= gid, "MTX"] *= 100
            indices = frame.index.get_indexer(patient.index)
            mask = patient.group_id <= gid
            np.testing.assert_array_equal(hist[indices][mask], predict_history(perturbed, cold[indices])[mask])
    print("label, order, single prediction and temporal checks passed")


if __name__ == "__main__":
    check_ode()
    check_inputs()
