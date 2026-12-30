"""评价进程专用。v153 计算四格交互，v154 仅补充相对 v153 的配对差。
从 NODE+VI 运行 python -B other/v153/guard.py other/v153/四格.py 153
"""
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
I = int(sys.argv[1])
assert I in (153, 154) and __debug__
O = ROOT / f"other/v{I}"
REPS = 5000


def check(p, h):
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h


def version(i):
    folder = ROOT / f"other/v{i}"
    for manifest in ("锁定.sha256", "runtime/frozen.sha256", "runtime/checked.sha256"):
        for row in (folder/manifest).read_text().splitlines():
            h, p = row.split("  ", 1)
            check(ROOT/p, h)
    plan = pd.read_csv(folder/"预测冻结.csv", index_col="tag")
    assert plan.index.is_unique and len(plan) == 152
    return ROOT / f"code/v{i}/代码实现{i}/data", plan


current, table = version(I)
previous, reference = version(151 if I == 153 else 153)
labels = ["base", "D", "X", "W", "C"] if I == 153 else ["base", "D", "X", "C", "N"]


def read(profile, design):
    parts = []
    for tag in table.index:
        if not tag.startswith(f"{profile}_N_{design}") or tag.endswith("_control"):
            continue
        q = table.loc[tag]
        k = tag.split("_", 2)[-1]
        p = current / "private" / (k + ".csv")
        check(p, q.held)
        g = pd.read_csv(p, float_precision="round_trip")
        assert hashlib.sha256(g.obs.to_numpy("<i8").tobytes()).hexdigest() == q.obs
        for j, a in enumerate(["base", "D", "X", "N", "N"]):
            key = f"{profile}_{a}_{k}"
            path, tab = (previous, reference) if j == 3 else (current, table)
            t = tab.loc[key]
            for attr in ["seed", "obs", "held", "query", "scaler", "initial", "n"]:
                assert q[attr] == t[attr]
            file = path / "pred" / (key + ".npy")
            check(file, t.prediction)
            g[labels[j]] = np.load(file, allow_pickle=False)[:, 0]
        parts.append(g)
    z = pd.concat(parts, ignore_index=True)
    assert z.obs.is_unique and len(z) == (3044 if design == "t" else 5478)
    return z


def evaluate(frame, profile, design, region):
    y = frame.MTX.to_numpy()
    idx = np.unique(frame.patient, return_inverse=True)[1]
    keys = int(idx.max()+1)
    assert (y > 0).all() and keys >= 5
    z = frame[labels].to_numpy()
    ratio = z/y[:, None]
    matrix = np.column_stack([np.ones(len(y)), y, y**2, (z-y[:, None])**2,
                              ((ratio > .5) & (ratio < 2))*100., abs(ratio-1)*100.])
    block = np.stack([np.bincount(idx, weights=c) for c in matrix.T], axis=1)
    contrasts = {"C-base": [-1,0,0,0,1], "C-D": [0,-1,0,0,1], "C-X": [0,0,-1,0,1],
                 "C-W": [0,0,0,-1,1], "interaction": [0,-1,1,-1,1]}
    if I == 154:
        contrasts = {"N-C": [0,0,0,-1,1]}
    coefs = np.array(list(contrasts.values()), dtype=float).T
    assert (coefs.sum(0) == 0).all()

    def differences(b):
        n, sy, sy2 = b[:, :3].T
        sst = sy2-sy**2/n
        assert (sst > 0).all()
        se, hit, ape = [v@coefs for v in np.split(b[:, 3:], 3, axis=1)]
        return np.stack([-se/sst[:, None], hit/n[:, None], ape/n[:, None], se], axis=2)

    total = block.sum(0, keepdims=True)
    point = differences(total)[0]
    loo = differences(total-block)
    rng = np.random.default_rng(20261226)
    reps = np.concatenate([differences(block[rng.integers(keys, size=(100,keys))].sum(1))
                           for _ in range(REPS//100)])
    for j, title in enumerate(contrasts):
        for m, metric in enumerate(["R2","H","MAPE","SSE"]):
            lo, hi = np.quantile(reps[:,j,m],[.025,.975])
            yield dict(profile=profile,design=design,region=region,contrast=title,metric=metric,
                       delta=point[j,m],low95=lo,high95=hi,min_remove=loo[:,j,m].min(),
                       max_remove=loo[:,j,m].max(),patients=keys,observations=len(y),reps=REPS)


records = []
for profile in ["full", "reduced"]:
    for design in ["r42", "t"]:
        g = read(profile, design)
        masks = {"all": g.TAD >= 0, "0_6": g.TAD <= 6,
                 "6_15": (g.TAD > 6) & (g.TAD <= 15), "gt15": g.TAD > 15}
        for region, mask in masks.items():
            records.extend(evaluate(g[mask], profile, design, region))
result = pd.DataFrame(records)
if I == 153:
    verified = pd.read_csv(O/"相对D.csv")
    for r in result[result.contrast.isin(["C-D","C-X"])].itertuples():
        name = r.contrast.replace("C-", "N-")
        v = verified.query("profile==@r.profile and design==@r.design and region==@r.region and contrast==@name and metric==@r.metric")
        assert len(v) == 1
        for field in ["delta", "low95", "high95", "min_remove", "max_remove"]:
            np.testing.assert_allclose(v[field].iloc[0], getattr(r, field), atol=1.e-7, rtol=1.e-7)
result.to_csv(O/("四格比较.csv" if I==153 else "相对C.csv"),index=False,mode="x",float_format="%.12g")
print("Matched estimates checked",len(result))
