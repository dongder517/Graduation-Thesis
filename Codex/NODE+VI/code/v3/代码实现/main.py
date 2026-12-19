"""按患者五折训练，汇总折外预测和原始固定测试清单。"""
import argparse

import numpy as np
from sklearn.model_selection import GroupKFold

from data_process import (SEED, _cfg, create_inputs, create_dataset_tensors,
                          load_and_clean_data, split_and_normalize)
from evaluate import calculate_clinical_metrics
from predict import predict_test, predict_history
from train import set_seed, train_phase1, train_phase2


def report(name, frame, pred):
    metrics = calculate_clinical_metrics(frame.MTX.to_numpy(), pred)
    print(name, len(pred), {k: round(float(v), 6) for k, v in metrics.items()})
    return metrics


def run_experiment(dev=False):
    data, test = load_and_clean_data()
    assert set(data.ID2).isdisjoint(test.ID2)
    folds = GroupKFold(_cfg["data"]["folds"], shuffle=True, random_state=SEED)
    oof = np.full(len(data), np.nan)
    predictions = []
    for i, (a, b) in enumerate(folds.split(data, groups=data.ID2)):
        set_seed(SEED + i)
        frames = split_and_normalize(data.iloc[a], data.iloc[b], test)
        assert set(frames[0].ID2).isdisjoint(frames[1].ID2)
        train = create_dataset_tensors(frames[0])
        model_p2 = train_phase2(train_phase1(train), train)
        oof[b] = predict_test(model_p2, create_inputs(frames[1])).numpy()
        report(f"fold {i}", frames[1], oof[b])
        if not dev:
            inputs = create_inputs(frames[2].drop(columns="MTX"))
            predictions.append(predict_test(model_p2, inputs).double().numpy())
    report("development OOF", data, oof)
    report("development OOF with prior courses", data, predict_history(data, oof))
    if not dev:
        cold = np.mean(predictions, axis=0)
        report("test", test, cold)
        report("test with prior courses", test, predict_history(test, cold))
        return test, cold


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    run_experiment(parser.parse_args().dev)
