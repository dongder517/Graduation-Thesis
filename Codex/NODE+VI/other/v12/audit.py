"""Run from code/v12/代码实现12 with python ../../../other/v12/audit.py."""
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
from train import set_seed


def check_ode():
    p = torch.tensor([[[5., 18., 3., .3]], [[8., 25., 5., .11]]], dtype=torch.double).log().requires_grad_()
    segments = torch.tensor([[[2500., .5, 3.], [8000., 3., 0]], [[15000., 2., 0], [0., 0., 0.]]],
                            dtype=torch.double)
    idx = torch.tensor([0, 1, 1, 0, 0, 1])
    tad = torch.tensor([0., 0., 8., 9., 40., 120.], dtype=torch.double)
    solver = DifferentiableTwoCompSolver()
    ref, aux = [], []
    cr = torch.tensor([95., 150.], dtype=torch.double)
    for i, t in zip(idx, tad):
        cl, v1, v2, q = p.detach().exp().numpy()[i, 0]
        cm = 2. + .0123 * (min(140., cr[i].item()) - 87)
        matrix = np.array([[-(cl+q)/v1, q/v2, 0, 0, 0], [q/v1, -q/v2, 0, 0, 0],
                           [.1*cl/v1, 0, -(cm+.429)/21.6, .429/27.7, 0],
                           [0, 0, .429/21.6, -.429/27.7, 0], [0, 0, 0, 0, 0]])
        c = 0
        for amt, d, lag in segments[i].numpy():
            if d:
                matrix[0, 4] = amt / d
                c += (expm(matrix[:4, :4] * (t.item()+lag)) @ expm(matrix*d)[:4, 4])
        ref.append(c[0]/v1)
        aux.append(c[2]/21.6)
    actual = solver(p, segments, idx, tad).detach().numpy().flatten()
    np.testing.assert_allclose(actual, ref, rtol=1e-9)
    print("ODE max abs", max(abs(actual-ref)))
    parent, oh = solver(p, segments, idx, tad, cr)
    torch.testing.assert_close(parent, solver(p, segments, idx, tad))
    np.testing.assert_allclose(oh.detach().numpy().flatten(), aux, rtol=1e-9)
    print("7-OH max abs", max(abs(oh.detach().numpy().flatten()-aux)))
    assert torch.autograd.gradcheck(solver, (p, segments, idx, tad, cr))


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

    def scramble(file, *args, **kwargs):
        cols = kwargs["usecols"]
        if file.name == "test_nn.csv":
            assert cols == [0, 3]
        if "MTX" in cols:
            assert cols == ["MTX"] and callable(kwargs["skiprows"])
        df = real_read(file, *args, **kwargs)
        if "TAD" in df:
            df.loc[df.AMT.isna(), features + labs] = -999
        return df

    with patch.object(data, "observation_targets", safe_targets), patch.object(pd, "read_csv", scramble):
        dev2, test2 = load_and_clean_data()
    pd.testing.assert_frame_equal(dev, dev2)
    pd.testing.assert_frame_equal(test, test2)
    try:
        real_targets(test.index, "7-OH MTX")
    except ValueError:
        pass
    else:
        raise AssertionError("未拒绝测试患者代谢物请求")
    set_seed(SEED)
    for i, (a, b) in enumerate(GroupKFold(5, shuffle=True, random_state=42).split(dev, groups=dev.ID2)):
        assert not set(dev.iloc[a].ID2) & set(dev.iloc[b].ID2)
        train, val, frame = split_and_normalize(dev.iloc[a], dev.iloc[b], test)
        train2, val2, _ = split_and_normalize(dev.iloc[a], dev.iloc[b], test.assign(Cr=10000))
        pd.testing.assert_frame_equal(train, train2)
        pd.testing.assert_frame_equal(val, val2)
        import train as training
        requests = []
        def verify_rows(file, *args, **kwargs):
            cols = kwargs["usecols"]
            assert "MTX" not in cols
            if "7-OH MTX" in cols:
                raw = real_read(file, encoding="gb18030",skiprows=range(1,5), usecols=["AMT"])
                allowed = set(np.flatnonzero(raw.AMT.isna())[train.index] + 5)
                assert {i for i in range(1,len(raw)+5) if not kwargs["skiprows"](i)} == allowed
                requests.append(len(allowed))
            return real_read(file,*args,**kwargs)
        with patch.object(pd,"read_csv",verify_rows):
            if i:
                training.observation_targets(train.index, "7-OH MTX")
            else:
                fitted = training.fit_model(train)
        assert requests == [len(train)]
        if i:
            continue
        pred = predict_test(*fitted, frame)
        try:
            predict_test(*fitted, frame.assign(**{"7-OH MTX":1}))
        except ValueError:
            pass
        else:
            raise AssertionError("不应允许代谢物输入")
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
