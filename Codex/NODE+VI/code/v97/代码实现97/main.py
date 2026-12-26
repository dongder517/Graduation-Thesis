"""按患者五折训练，汇总折外预测和原始固定测试清单。"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import GroupKFold

from data_process import (SEED, _cfg, observation_targets,
                          load_and_clean_data, split_and_normalize)
from evaluate import calculate_clinical_metrics
from predict import predict_test
from train import set_seed, fit_base


def report(name, target, pred):
    metrics = calculate_clinical_metrics(np.asarray(target), pred)
    print(name, len(pred), {k: round(float(v), 6) for k, v in metrics.items()})
    return metrics


def run_fold(job):
    i, raw, b, query, external = job
    set_seed(SEED + i)
    if not set(raw.ID2).isdisjoint(query.ID2) or "MTX" in query:
        raise ValueError("外折隔离失败")
    frames = split_and_normalize(raw, query, external)
    model = fit_base(frames[0])
    held = predict_test(model, frames[1])
    test = predict_test(model, frames[2]) if external is not None else None
    return b, held, test


def run_experiment(dev=True, workers=1):
    data, test = load_and_clean_data()
    if not set(data.ID2).isdisjoint(test.ID2) or {"MTX", "7-OH MTX"}.intersection(test):
        raise ValueError("测试隔离失败")
    folds = GroupKFold(_cfg["data"]["folds"], shuffle=True, random_state=SEED)
    splits = list(folds.split(data, groups=data.ID2))
    jobs = [(i, data.iloc[a], b, data.iloc[b].drop(columns="MTX"), None if dev else test)
            for i, (a, b) in enumerate(splits)]
    if workers == 1:
        results = list(map(run_fold, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_fold, jobs))
    oof = np.full(len(data), np.nan)
    predictions = []
    for i, (b, pred, external) in enumerate(results):
        if not np.array_equal(b, splits[i][1]) or pred.shape != b.shape:
            raise ValueError("验证清单错位")
        oof[b] = pred
        if not dev:
            if external.shape != (len(test),) or not np.isfinite(external).all() or (external <= 0).any():
                raise ValueError("测试预测不完整")
            predictions.append(external)
    if not np.isfinite(oof).all() or (oof <= 0).any():
        raise ValueError("验证预测不完整")
    for i, (_, b) in enumerate(splits):
        report(f"fold {i}", data.iloc[b].MTX, oof[b])
    report("development OOF", data.MTX, oof)
    if not dev:
        cold = np.mean(predictions, axis=0)
        target = observation_targets(test.index)
        report("test", target, cold)
        return test, target, cold


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-fixed", action="store_true", help="仅用于选定模型冻结后的一次性评分")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run_experiment(dev=not args.score_fixed, workers=args.workers)
