"""按患者五折训练，汇总折外预测和原始固定测试清单。"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import GroupKFold

from data_process import (SEED, _cfg, observation_targets,
                          load_and_clean_data, split_and_normalize)
from evaluate import calculate_clinical_metrics
from predict import predict_test
from train import set_seed, fit_model


def report(name, target, pred):
    metrics = calculate_clinical_metrics(np.asarray(target), pred)
    print(name, len(pred), {k: round(float(v), 6) for k, v in metrics.items()})
    return metrics


def run_fold(job):
    i, data, a, b, test, dev = job
    set_seed(SEED + i)
    train, val, frame = split_and_normalize(data.iloc[a], data.iloc[b], test)
    if not set(train.ID2).isdisjoint(val.ID2):
        raise ValueError("训练与验证患者重叠")
    fitted = fit_model(train, data.iloc[a])
    pred = predict_test(*fitted, val.drop(columns="MTX"))
    return b, pred, None if dev else predict_test(*fitted, frame)


def run_experiment(dev=False, workers=1):
    data, test = load_and_clean_data()
    if not set(data.ID2).isdisjoint(test.ID2) or "MTX" in test:
        raise ValueError("测试隔离失败")
    folds = GroupKFold(_cfg["data"]["folds"], shuffle=True, random_state=SEED)
    splits = list(folds.split(data, groups=data.ID2))
    offsets = _cfg["seed_offsets"]
    jobs = [(i + offset, data, a, b, test, dev) for offset in offsets
            for i, (a, b) in enumerate(splits)]
    if not offsets or len({job[0] for job in jobs}) != len(jobs):
        raise ValueError("请指定互异的训练种子")
    if workers == 1:
        results = list(map(run_fold, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_fold, jobs))
    members = np.full((len(offsets), len(data)), np.nan)
    predictions = []
    for j, (b, pred, external) in enumerate(results):
        k, i = divmod(j, len(splits))
        if not np.array_equal(b, splits[i][1]) or pred.shape != b.shape:
            raise ValueError("验证清单错位")
        members[k, b] = pred
        if not dev:
            if external.shape != (len(test),) or not np.isfinite(external).all() or (external<=0).any():
                raise ValueError("测试预测不完整")
            predictions.append(external)
    if not np.isfinite(members).all() or (members<=0).any():
        raise ValueError("验证预测不完整")
    oof = members.mean(axis=0)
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
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    run_experiment(**vars(parser.parse_args()))
