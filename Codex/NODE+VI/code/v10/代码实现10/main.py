"""按患者五折训练，汇总折外预测和原始固定测试清单。"""
import argparse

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


def run_experiment(dev=False):
    data, test = load_and_clean_data()
    if not set(data.ID2).isdisjoint(test.ID2) or "MTX" in test:
        raise ValueError("测试隔离失败")
    folds = GroupKFold(_cfg["data"]["folds"], shuffle=True, random_state=SEED)
    oof = np.full(len(data), np.nan)
    predictions = []
    for i, (a, b) in enumerate(folds.split(data, groups=data.ID2)):
        set_seed(SEED + i)
        frames = split_and_normalize(data.iloc[a], data.iloc[b], test)
        if not set(frames[0].ID2).isdisjoint(frames[1].ID2):
            raise ValueError("训练与验证患者重叠")
        fitted = fit_model(frames[0])
        oof[b] = predict_test(*fitted, frames[1].drop(columns="MTX"))
        report(f"fold {i}", frames[1].MTX, oof[b])
        if not dev:
            predictions.append(predict_test(*fitted, frames[2]))
    report("development OOF", data.MTX, oof)
    if not dev:
        cold = np.mean(predictions, axis=0)
        target = observation_targets(test.index)
        report("test", target, cold)
        return test, target, cold


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    run_experiment(parser.parse_args().dev)
