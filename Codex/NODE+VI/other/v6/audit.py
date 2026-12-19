"""Run from code/v6/代码实现6 with python ../../../other/v6/audit.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
import torch
from scipy.linalg import expm
from sklearn.model_selection import GroupKFold

from data_process import SEED, load_and_clean_data, split_and_normalize
from model import DifferentiableTwoCompSolver
from predict import predict_test
from train import set_seed, fit_model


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
    from unittest.mock import patch
    from data_process import features, labs
    import data_process as data

    dev, test = load_and_clean_data()
    assert (len(dev), len(test), dev.ID2.nunique(), test.ID2.nunique()) == (5478, 578, 675, 76)
    assert not set(dev.ID2) & set(test.ID2)
    assert test.index.is_unique and "MTX" not in test and "7-OH MTX" not in test
    # 追踪所有 MTX 取数请求，并破坏所有采血行生化指标，验证模型输入完全不变。
    real_read = pd.read_csv
    real_targets = data.observation_targets

    def safe_targets(indices):
        assert set(indices) == set(dev.index)
        return real_targets(indices)

    cutoff = test.start.median()

    def scramble(file, *args, **kwargs):
        cols = kwargs["usecols"]
        if file.name == "test_nn.csv":
            assert cols == [0, 3]
        if "MTX" in cols:
            assert cols == ["MTX"] and callable(kwargs["skiprows"])
        df = real_read(file, *args, **kwargs)
        if "TAD" in df:
            stamps = pd.to_datetime(df.Date + " " + df.Time, format="mixed")
            cols = [c for c in features + labs if c not in ("Cr", "AST")]
            df.loc[df.AMT.isna(), cols] = -999
            changed = df.AMT.isna() & df.ID2.isin(test.ID2) & (stamps > cutoff - pd.Timedelta(hours=48))
            df.loc[changed, ["Cr", "AST"]] *= 100
        return df

    with patch.object(data, "observation_targets", safe_targets), patch.object(pd, "read_csv", scramble):
        dev2, test2 = load_and_clean_data()
    pd.testing.assert_frame_equal(dev, dev2)
    pd.testing.assert_frame_equal(test[test.start <= cutoff], test2[test2.start <= cutoff])
    raw = real_read(data.DATA / "甲氨蝶呤.csv", encoding="gb18030", skiprows=range(1, 5),
                    usecols=["AMT", "ID2", "Cr", "AST", "TAD", "Date", "Time"])
    draws = raw[raw.AMT.isna()].reset_index(drop=True)
    # 直接按给药时间过滤独立重算；测试清单以外的同患者非药物检验也可存在。
    for _, row in test.drop_duplicates("group_id").iterrows():
        person = test.loc[test.ID2 == row.ID2]
        if len(person) != (draws.ID2 == row.ID2).sum():
            continue
        for name, lab, mask in [("cr_early", "Cr", person.TAD < 24),
                                ("cr_late", "Cr", person.TAD.between(24, 72)),
                                ("ast_response", "AST", person.TAD <= 72)]:
            linked = person.loc[mask].copy()
            linked["change"] = draws.loc[linked.index, lab] / linked[lab]
            past = linked.groupby("group_id").agg(end=("stamp", "max"), value=("change", "mean"))
            past = past.loc[past.end <= row.start - pd.Timedelta(hours=48)]
            np.testing.assert_allclose(row[name], past.value.mean() if len(past) else 1.0)

    set_seed(SEED)
    for i, (a, b) in enumerate(GroupKFold(5, shuffle=True, random_state=42).split(dev, groups=dev.ID2)):
        assert not set(dev.iloc[a].ID2) & set(dev.iloc[b].ID2)
        if i:
            continue
        train, val, frame = split_and_normalize(dev.iloc[a], dev.iloc[b], test)
        train2, val2, _ = split_and_normalize(dev.iloc[a], dev.iloc[b], test.assign(Cr=10000))
        pd.testing.assert_frame_equal(train, train2)
        pd.testing.assert_frame_equal(val, val2)
        fitted = fit_model(train)
        pred = predict_test(*fitted, frame)
        try:
            predict_test(*fitted, frame.assign(MTX=42))
        except ValueError:
            pass
        else:
            raise AssertionError("预测接口接受了 MTX 标签")
        np.testing.assert_allclose(pred, predict_test(*fitted, frame.iloc[::-1])[::-1], rtol=2e-5)
        for j in range(0, len(frame), 37):
            np.testing.assert_allclose(pred[j], predict_test(*fitted, frame.iloc[[j]])[0], rtol=2e-5)
        np.testing.assert_array_equal(pred, predict_test(*fitted, frame.assign(ID2=-1)))
    print("PASS: isolation, feature timing, label rejection, ordering and single-row invariance")


if __name__ == "__main__":
    check_ode()
    check_inputs()
