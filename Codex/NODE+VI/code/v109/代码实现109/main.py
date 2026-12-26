"""默认只跑开发集。固定评分只加载已冻结的权重。"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from data_process import (SEED, QUERY, _cfg, observation_targets, partitions, read_table,
                          load_and_clean_data, fit_scaler, require)
from evaluate import calculate_clinical_metrics
from predict import predict_test, predict_saved, WEIGHTS
from train import set_seed, fit_base

FOLDS = _cfg["data"]["folds"]


def report(name, frame, pred):
    target = frame.MTX.to_numpy()
    metrics = calculate_clinical_metrics(target, pred)
    metrics["SSE"] = np.square(target-pred).sum()
    print(name, len(frame), frame.patient.nunique(),
          " ".join(f"{v:.9f}" for v in metrics.values()), flush=True)
    return metrics


def splits(data, seed=SEED):
    folds = GroupKFold(FOLDS, shuffle=True, random_state=seed)
    plans = list(folds.split(data, groups=data.patient))
    for year in (2019, 2021, 2023):
        a = np.flatnonzero(data.year < year)
        b = np.flatnonzero((data.first_year >= year) & (data.year < year+2))
        require(data.iloc[a].year.max() < data.iloc[b].year.min(), "时间穿越")
        plans.append((a, b))
    return plans


def run_fold(job):
    i, raw, b, query = job
    set_seed(SEED+i)
    require(set(raw.patient).isdisjoint(query.patient) and "MTX" not in query, "验证隔离失败")
    scaler = fit_scaler(raw)
    model = fit_base(raw, scaler)
    held = predict_test(model, query[QUERY], scaler)
    saved = (model.state_dict(), scaler) if i < FOLDS else None
    return b, held, saved


def run_experiment(workers=1):
    data, _ = load_and_clean_data()
    plans = splits(data)
    jobs = [(i, data.iloc[a], b, data.iloc[b].drop(columns="MTX"))
            for i, (a, b) in enumerate(plans)]
    if workers == 1:
        results = list(map(run_fold, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_fold, jobs))
    print("name n patients R2 RMSE MPE% MAPE% 2-Fold% SSE")
    for i, (b, p, _) in enumerate(results):
        require(np.array_equal(b, plans[i][1]), "折标签未对齐")
        report(f"fold{i}", data.iloc[b], p)
    for label, rows in [("oof", results[:FOLDS]), ("time", results[FOLDS:])]:
        pos = np.concatenate([b for b, _, _ in rows])
        p = np.concatenate([v for _, v, _ in rows])
        f = data.iloc[pos]
        require(len(np.unique(pos)) == len(pos) == (5478 if label == "oof" else 3044), "样本覆盖错误")
        report(label, f, p)
        for l, h in [(-1, 6), (6, 15), (15, 21), (21, 84), (84, np.inf)]:
            k = (f.TAD > l) & (f.TAD <= h)
            report(f"{label}.{h}", f.loc[k], p[k])
    WEIGHTS.parent.mkdir(exist_ok=True)
    torch.save([r[2] for r in results[:FOLDS]], WEIGHTS)


def fixed_predictions():
    _, fixed = partitions()
    table = read_table("test_nn.csv")
    pd.testing.assert_frame_equal(fixed.drop(columns="line").reset_index(drop=True), table, check_exact=True)
    return fixed, predict_saved(table[QUERY])


def score_fixed():
    torch.set_num_threads(1)
    fixed, pred = fixed_predictions()
    legacy = ~fixed.obs.isin(_cfg["data"]["legacy_extra"])
    require(legacy.sum() == 578, "历史分母错误")
    fixed["MTX"] = observation_targets(fixed.line)
    print("name n patients R2 RMSE MPE% MAPE% 2-Fold% SSE")
    report("fixed", fixed, pred)
    report("legacy", fixed.loc[legacy], pred[legacy])
    return fixed, pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-fixed", action="store_true", help="唯一冻结评估，不训练")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.score_fixed:
        score_fixed()
    else:
        run_experiment(args.workers)
