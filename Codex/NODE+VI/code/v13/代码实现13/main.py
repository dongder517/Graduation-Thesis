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
    fitted = fit_model(train)
    pred = predict_test(*fitted, val.drop(columns="MTX"))
    return b, pred, None if dev else predict_test(*fitted, frame)


def run_experiment(dev=False, workers=1):
    data, test = load_and_clean_data()
    if not set(data.ID2).isdisjoint(test.ID2) or "MTX" in test:
        raise ValueError("测试隔离失败")
    folds = GroupKFold(_cfg["data"]["folds"], shuffle=True, random_state=SEED)
    oof = np.full(len(data), np.nan)
    predictions = []
    jobs = [(i, data, a, b, test, dev) for i, (a, b) in enumerate(folds.split(data, groups=data.ID2))]
    if workers == 1:
        results = list(map(run_fold, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_fold, jobs))
    for i, (b, pred, external) in enumerate(results):
        oof[b] = pred
        report(f"fold {i}", data.iloc[b].MTX, pred)
        if not dev:
            predictions.append(external)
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
