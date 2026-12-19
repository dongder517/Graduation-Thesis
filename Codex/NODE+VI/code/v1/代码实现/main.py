"""python main.py 复跑；python main.py --dev 只评估开发集。"""
import argparse

from data_process import SEED, create_dataset_tensors, load_and_clean_data, split_and_normalize
from evaluate import calculate_clinical_metrics
from predict import predict_test
from train import set_seed, train_phase1, train_phase2


def run_experiment(dev=False):
    set_seed(SEED)
    frames = split_and_normalize(*load_and_clean_data())
    for i, df in enumerate(frames):
        assert all(set(df.ID2).isdisjoint(other.ID2) for other in frames[:i])
        print("patients, courses, samples", df.ID2.nunique(), df.group_id.nunique(), len(df))
    train, val = map(create_dataset_tensors, frames[:2])
    model_p2 = train_phase2(train_phase1(train), train, val)
    for name, frame in zip(["validation", "test"], frames[1:]):
        if dev and name == "test":
            break
        inputs, target = create_dataset_tensors(frame)
        pred = predict_test(model_p2, inputs)
        metrics = calculate_clinical_metrics(target.double().numpy(), pred.double().numpy())
        print(name, {k: round(float(v), 6) for k, v in metrics.items()})
    return model_p2, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    run_experiment(parser.parse_args().dev)
