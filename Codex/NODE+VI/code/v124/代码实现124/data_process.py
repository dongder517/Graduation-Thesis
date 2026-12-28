"""每进程一种条件，只接受独立分折器交付的本任务输入。"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
_cfg = json.loads((HERE / "config.json").read_text(encoding="utf8"))
SEED = _cfg["SEED"]
PROFILE = os.environ["MTX_PROFILE"]
ARM = os.environ["MTX_ARM"]
if PROFILE not in ("full", "reduced") or ARM not in _cfg["experiment"]["arms"]:
    raise ValueError("未登记的实验")
features = _cfg["features"] if PROFILE == "full" else ["Age","BSA2","BW"]
CLINICAL = ["Age","BSA2","BSA_DuBois"] + (["Cr"] if PROFILE == "full" else []) + ["Gender"]
_DATA = _cfg["data"]
DATA = HERE / _DATA["dir"]
BASE = features + ["Gender", "H"]
SEG = ["AMT", "duration", "lag"]
PLAN = [f"{key}_{i}" for key in SEG for i in range(3)]
QUERY = ["group_id", "TAD"] + BASE + PLAN


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fit_scaler(train):
    unique = train.drop_duplicates("group_id")[features]
    sd = unique.std(ddof=0)
    require((sd > 0).all(), "训练变量无变异")
    return unique.mean().tolist(), sd.tolist()


def split_and_normalize(frame, scaler):
    require(frame.columns.is_unique and set(frame.columns) == set(QUERY), "只接受基线、疗程、给药和查询时间")
    require(np.isfinite(frame.to_numpy()).all() and frame.TAD.ge(0).all()
            and frame.Gender.isin([1, 2]).all() and (frame[BASE] > 0).all().all(), "输入无效")
    require(len(frame.drop_duplicates(["group_id"] + BASE + PLAN)) == frame.group_id.nunique(),
            "同一疗程输入不一致")
    x = frame.copy()
    mean, sd = map(np.asarray, scaler)
    x[["norm_" + c for c in features]] = (frame[features].to_numpy()-mean)/sd
    if ARM=="X" and PROFILE=="full":
        # 药代幂次使用训练折参考值。只接受原始正数，禁用持出批统计。
        x["norm_ALB"]=np.log(frame.ALB/mean[features.index("ALB")])
    return x


def create_inputs(frame, scaler):
    f = split_and_normalize(frame, scaler)
    base = f.drop_duplicates("group_id").copy()
    base["BSA_DuBois"] = .007184 * base.H**.725 * base.BW**.425

    def tensor(cols):
        return torch.tensor(base[cols].to_numpy(), dtype=torch.float32)

    segments = tensor(PLAN).reshape(len(base), 3, 3).transpose(1, 2)
    amt, duration, lag = segments.unbind(-1)
    require((segments >= 0).all() and ((amt > 0) == (duration > 0)).all()
            and (amt[:, 0] > 0).all() and ((lag == 0) & (amt > 0)).any(1).all(), "段数据错误")
    return (tensor(["norm_" + c for c in features]), tensor(CLINICAL),
            segments, torch.tensor(pd.factorize(f.group_id)[0]), torch.tensor(f.TAD.to_numpy()))


def create_dataset_tensors(frame, scaler):
    require(not frame.patient.isin(_DATA["test_ranks"]).any(), "训练包含测试患者")
    return create_inputs(frame[QUERY], scaler), torch.tensor(frame.MTX.to_numpy(), dtype=torch.float32)
