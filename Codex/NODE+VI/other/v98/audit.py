"""在相应代码实现目录执行。仅检查无标签查询以及开发集，禁止读取固定浓度值。"""
from pathlib import Path
import io
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path.cwd()))
import data_process as dp
from data_process import QUERY
from model import (NeuroPK_Phase2, DifferentiableTwoCompSolver,
                   kl_divergence_standard_normal, prior_samples)
from predict import predict_saved, predict_test, WEIGHTS
from main import splits, fixed_predictions
from train import set_seed


def isolation():
    orig = pd.read_csv
    old = dp.HERE.parents[1] / "v0" / "代码实现0" / "data"
    manifest = orig(old/"test_nn.csv", usecols=[0, 3])
    former = orig(old/"train_nn.csv", usecols=[0, 3])
    df, dose = dp.read_events()
    test = df.ID2.isin(manifest.ID2)
    assert (df.patient.isin(dp._DATA["test_ranks"]) == test).all()
    assert set(df.ID[test]).isdisjoint(df.ID[~test])
    obs = df.loc[~dose].reset_index(drop=True)
    for table in [manifest, former]:
        assert np.array_equal(obs.iloc[table.iloc[:, 0]].ID2, table.ID2)
    assert len(set(manifest.ID2) & set(former.ID2)) == 1
    assert set(obs.index[obs.ID2.isin(manifest.ID2)]) - set(manifest.iloc[:, 0]) == set(dp._DATA["legacy_extra"])
    allowed = set(df.index[~dose & ~test]+5)
    calls = []

    def guard(path, *a, **kw):
        if Path(path) == dp.RAW:
            assert "7-OH MTX" not in kw["usecols"]
            if "MTX" in kw["usecols"]:
                selected = {j for j in range(5, len(df)+5) if not kw["skiprows"](j)}
                assert selected == allowed
                calls.append(len(selected))
        return orig(path, *a, **kw)

    with patch.object(pd, "read_csv", guard):
        dev, fixed = dp.partitions()
        dev["MTX"] = dp.observation_targets(dev.line)
        q, p = fixed_predictions()
    assert calls == [5478]
    pd.testing.assert_frame_equal(dp.read_table("tran_nn.csv"), dev.drop(columns="line").reset_index(drop=True),
                                  check_exact=True)
    pd.testing.assert_frame_equal(q, fixed)
    assert not {"MTX", "7-OH MTX"} & set(fixed)
    # 只替换原始字节，不解析旧浓度。采血行的基线同时全部改成无效值。
    lines = dp.RAW.read_bytes().splitlines(keepends=True)
    assert len(lines) == len(df)+5
    for j in df.index:
        row = lines[j+5].split(b",")
        if test[j]:
            row[11:13] = [b"INVALID", b"INVALID"]
        if not dose[j]:
            row[13:41] = [b"-111"]*28
        lines[j+5] = b",".join(row)
    poisoned = b"".join(lines)

    def mutate(path, *args, **kw):
        return orig(io.BytesIO(poisoned) if Path(path) == dp.RAW else path, *args, **kw)

    with patch.object(pd, "read_csv", mutate):
        a, b = dp.partitions()
        a["MTX"] = dp.observation_targets(a.line)
        pd.testing.assert_frame_equal(a, dev, check_exact=True)
        pd.testing.assert_frame_equal(b, fixed, check_exact=True)
        np.testing.assert_array_equal(p, predict_saved(b[QUERY]))
    # 逐条只用本患者采血前缀，从最近一段向前独立重建本次输注。
    byline = pd.concat([dev, fixed]).set_index("line")
    for _, group in df.groupby("patient"):
        course = []
        for j, r in group.iterrows():
            if dose[j]:
                end = pd.Timestamp(r["Date over"]+" "+r["Time over"])
                if end < r.stamp:
                    end += pd.Timedelta(days=1)
                if course and (r.stamp-course[-1][1]).total_seconds() > 43200:
                    course.clear()
                course.append((r.stamp, end, r.AMT, j))
            else:
                f = byline.loc[j+5]
                stop = max(x[1] for x in course)
                assert abs(f.TAD - (r.stamp-stop).total_seconds()/3600) < 1e-9
                np.testing.assert_array_equal(f[dp.BASE], df.loc[course[0][3], dp.BASE])
                for k, (start,end,d,_) in enumerate(course):
                    assert d == f[f"AMT_{k}"]
                    assert abs(f[f"duration_{k}"]-(end-start).total_seconds()/3600)<1e-9
                    assert abs(f[f"lag_{k}"]-(stop-end).total_seconds()/3600)<1e-9
                assert sum(f[f"AMT_{k}"]>0 for k in range(3)) == len(course)
    print("isolation", len(dev), len(fixed), len(calls), "mutation PASS")
    return dev, fixed


def numerics():
    solver = DifferentiableTwoCompSolver()
    pars = torch.tensor([[[5., 17., 2., .08], [3., 27., 11., 1.4]]], dtype=torch.double).log().requires_grad_()
    # 叠加、间歇、分段速率、零点和末节点外延。
    segments = torch.tensor([[[2000., .8, 3.], [6000., 1.5, 1.8], [1000., .6, 0.]]], dtype=torch.double)
    t = torch.tensor([0., .1, 2., 6.2, 14., 30., 120., 312.], dtype=torch.double)
    rates = torch.linspace(1., 1.55, len(solver.knots), dtype=torch.double)[None].requires_grad_()
    ix = torch.zeros(len(t), dtype=torch.long)
    def fun(x, r):
        return solver(x, segments, ix, t, r)
    assert torch.autograd.gradcheck(fun, (pars, rates))
    out = fun(pars, rates).detach().numpy()
    knots, rate = solver.knots.numpy(), rates.detach().numpy()[0]
    errors = []
    for col, (cl, v, vp, q) in enumerate(pars.detach().exp().numpy()[0]):
        seg = segments.numpy()[0]
        endpoints = np.unique(np.r_[-seg[:, 1]-seg[:, 2], -seg[:, 2], t, knots])
        state = np.zeros(3)
        for a, b in zip(endpoints, endpoints[1:]):
            mid = (a+b)/2
            R = sum(d/h for d, h, lag in seg if -lag-h < mid < -lag)
            def rhs(time, y):
                c, cp = y[0]/v, y[1]/vp
                r = np.interp(time, knots, rate)
                return [R-r*cl*c-r*q*(c-cp), r*q*(c-cp), r*cl*c]
            sol = solve_ivp(rhs, (a,b), state, method="DOP853", atol=1e-12, rtol=1e-12)
            assert sol.success
            state = sol.y[:, -1]
            assert state.min() >= -1e-8
            if b >= 0:
                assert abs(state.sum()-seg[:, 0].sum()) < 1e-7
            if b in t.numpy():
                errors.append(abs(state[0]/v-out[t.numpy()==b, col][0]))
    assert max(errors) < 1e-8
    mu, lv = torch.randn(2, 7, dtype=torch.double), torch.randn(2, 7, dtype=torch.double)
    normal = torch.distributions.Normal
    kl = torch.distributions.kl_divergence(normal(mu, (.5*lv).exp()), normal(0., 1.)).sum(-1)
    torch.testing.assert_close(kl, kl_divergence_standard_normal(mu, lv))
    for order in (None, 3):
        z, w = prior_samples(order)
        torch.testing.assert_close(w@z, torch.zeros(4))
        expected = torch.eye(4)
        if "reference_covariance" in dp._cfg:
            a,b,c = dp._cfg["reference_covariance"]
            between,within = dp._cfg["cl_variances"]
            expected[0,1] = expected[1,0] = c/np.sqrt(a*b) * np.sqrt(between/(between+within))
            from train import combine_effects
            axes = torch.eye(5, dtype=torch.double)
            latent = combine_effects(axes[:, :4, None].transpose(1,2), axes[:, None, 4:],
                                     torch.arange(5)).squeeze(1)
            torch.testing.assert_close(latent.T@latent, expected.double(), atol=1e-7, rtol=1e-7)
        torch.testing.assert_close((z.T*w)@z, expected)
    print("DOP853 max abs", max(errors), "mass, gradient, KL, quadrature PASS")


def validation(dev, fixed):
    states = torch.load(WEIGHTS, weights_only=True)
    assert len(states) == 5
    oof = np.full(len(dev), np.nan)
    for i, (a,b) in enumerate(splits(dev)):
        tr, va = dev.iloc[a], dev.iloc[b]
        assert set(tr.patient).isdisjoint(va.patient)
        if i >= 5:
            continue
        state, scaler = states[i]
        assert scaler == dp.fit_scaler(tr)
        model = NeuroPK_Phase2()
        model.load_state_dict(state, strict=True)
        assert model.net.velocity.weight.norm() > 0 and model.net.head.weight.norm() > 0
        frame = va[QUERY]
        with patch.object(pd, "read_csv", side_effect=AssertionError("unexpected disk read")):
            oof[b] = predict_test(model, frame, scaler)
            for col in ["MTX", "7-OH MTX", "CL", "patient"]:
                try:
                    predict_test(model, frame.iloc[:1].assign(**{col: 0}), scaler)
                except ValueError:
                    pass
                else:
                    raise AssertionError("non-whitelist field accepted")
            np.testing.assert_allclose(predict_test(model, frame.iloc[:3], scaler), oof[b[:3]], rtol=1e-5)
            subjects = va.drop_duplicates("patient")[QUERY].reset_index(drop=True)
            times = [0, 1, 2, 4, 6, 8, 10, 12, 15, 16, 21, 24, 32, 48, 64, 84, 128, 256, 600]
            grid = subjects.loc[subjects.index.repeat(len(times))].reset_index(drop=True)
            grid["TAD"] = np.tile(times, len(subjects))
            p = predict_test(model, grid, scaler).reshape(-1,len(times))
            assert (np.diff(p, axis=1) <= 0).all()
            scaled = frame.copy()
            scaled[["AMT_0","AMT_1","AMT_2"]] *= 1.25
            np.testing.assert_allclose(predict_test(model, scaled, scaler), oof[b]*1.25, rtol=2e-5)
    print("reloaded SSE", np.sum((dev.MTX.to_numpy()-oof)**2))
    for l,h in [(-1,6),(6,15),(15,21),(21,84),(84,np.inf)]:
        k = (dev.TAD>l)&(dev.TAD<=h)
        y, p = dev.MTX.to_numpy()[k], oof[k]
        print("bin", h, "p/y quantiles", np.quantile(p/y,[.1,.5,.9]).round(4), "mean error",
              round(np.mean(p-y),5), "over", sum(p>=2*y), "under", sum(p<=.5*y))
    print("PASS", len(np.unique(dev.patient)), "patients")


if __name__ == "__main__":
    set_seed(42)
    numerics()
    validation(*isolation())
