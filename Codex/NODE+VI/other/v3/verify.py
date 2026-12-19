"""从 code/v3/代码实现 运行。复核指标、历史延迟敏感性和整人 bootstrap。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import numpy as np
from main import run_experiment, report
from predict import predict_history


def check(frame, pred):
    y = frame.MTX.to_numpy()
    ratio = pred / y
    sse = (pred - y) ** 2
    direct = [1 - sse.sum() / ((y - y.mean()) ** 2).sum(),
              100 * np.mean((ratio > 0.5) & (ratio < 2)),
              100 * np.mean(np.abs(ratio - 1))]
    metrics = report("test recheck", frame, pred)
    np.testing.assert_allclose(direct, [metrics[k] for k in ("R2", "2-Fold(%)", "MAPE(%)")])
    # 整患者有放回重采样。同一患者内保留原顺序、所有疗程与所有观测。
    by_patient = frame.assign(sse=sse, y2=y**2, n=1).groupby("ID2")[["MTX", "y2", "sse", "n"]].sum()
    rng = np.random.default_rng(42)
    draw = rng.integers(len(by_patient), size=(5000, len(by_patient)))
    total, squares, err, counts = by_patient.to_numpy()[draw].sum(axis=1).T
    print("R2 percentile interval", np.quantile(1 - err / (squares - total**2/counts), [.025, .975]))


if __name__ == "__main__":
    test, cold = run_experiment()
    check(test, cold)
    history = predict_history(test, cold)
    check(test, history)
    print("changed predictions", (cold != history).sum(), test.loc[cold != history, "ID2"].nunique())
    for hours in (48, 72, 168):
        report(f"delay {hours} h", test, predict_history(test, cold, hours))
    first = test.start.eq(test.groupby("ID2").start.transform("min"))
    np.testing.assert_array_equal(history[first], cold[first])
    report("first course", test[first], cold[first])
    report("later courses", test[~first], history[~first])
