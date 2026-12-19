"""原始输注事件和固定的患者隔离划分。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

_cfg = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf8"))
SEED = _cfg["SEED"]
features = _cfg["features"]
time_features = _cfg["time_features"]
_DATA = _cfg["data"]
DATA = Path(__file__).parent / _DATA["dir"]


def load_and_clean_data():
    cols = ["ID2", "Date", "Time", "duration", "AMT", "TAD", "MTX"] + features
    df = pd.read_csv(DATA / "甲氨蝶呤.csv", encoding="gb18030", skiprows=range(1, 5),
                     usecols=cols, low_memory=False)
    df["stamp"] = pd.to_datetime(df.Date + " " + df.Time, format="mixed")
    dose = df.AMT.notna()
    if not (dose ^ df.MTX.notna()).all() or df.groupby("ID2").stamp.diff().dt.total_seconds().lt(0).any():
        raise ValueError("需要按患者时间顺序排列的给药和采样事件")
    inf = df.loc[dose].copy()
    inf["duration"] = inf.duration.astype(float)
    if not (inf[["duration", "AMT"]] > 0).all().all():
        raise ValueError("非正输注量或时长")
    inf["end"] = inf.stamp + pd.to_timedelta(inf.duration, unit="h")
    gap = (inf.stamp - inf.groupby("ID2").end.shift()).dt.total_seconds() / 3600
    inf["group_id"] = (gap.isna() | gap.gt(_DATA["gap_hours"])).cumsum()
    group = inf.groupby("group_id")
    inf["lag"] = ((group.end.transform("last") - inf.end).dt.total_seconds() / 3600).clip(lower=0)
    inf["segment"] = group.cumcount()
    plan = inf.pivot(index="group_id", columns="segment", values=["AMT", "duration", "lag"])
    plan.columns = [f"{key}_{i}" for key, i in plan.columns]
    base = group.first()[features].join(plan.fillna(0))
    base[time_features] = group[["AMT", "duration"]].sum()

    obs = df.loc[~dose, ["ID2", "TAD", "MTX", "stamp"]].copy()
    obs["group_id"] = inf.group_id.reindex(df.index).groupby(df.ID2).ffill().loc[obs.index].astype(int)
    if (obs.stamp < obs.group_id.map(group.stamp.last())).any() or not (obs.TAD >= 0).all():
        raise ValueError("无有效的停滴后时间")
    obs = obs.join(base, on="group_id").reset_index(drop=True)
    # 只读取原始观测位置和患者键，不读取派生表中的标签、协变量或 PK 参数。
    manifest = pd.read_csv(DATA / "test_nn.csv", usecols=[0, 3])
    idx = manifest.iloc[:, 0].to_numpy()
    if not manifest.ID2.equals(obs.loc[idx, "ID2"].reset_index(drop=True)) or len(set(idx)) != len(idx):
        raise ValueError("测试清单与原始表不一致")
    test_df = obs.loc[idx].copy()
    train_full_df = obs.loc[~obs.ID2.isin(test_df.ID2)].copy()
    return train_full_df, test_df


def split_and_normalize(train_full_df, test_df):
    splitter = GroupShuffleSplit(n_splits=1, test_size=_DATA["test_size"], random_state=SEED)
    tr, va = next(splitter.split(train_full_df, groups=train_full_df.ID2))
    frames = [train_full_df.iloc[tr].copy(), train_full_df.iloc[va].copy(), test_df.copy()]
    cols = features + time_features
    fit = frames[0].drop_duplicates("group_id")[cols]
    median = fit.median()
    scaler = StandardScaler().fit(fit.fillna(median))
    for frame in frames:
        frame[cols] = frame[cols].fillna(median)
        frame[["norm_" + c for c in cols]] = scaler.transform(frame[cols])
    return frames


def create_dataset_tensors(dataframe):
    """疗程级输入与观测级查询分开，返回 (输入元组, 标签)。"""
    index, _ = pd.factorize(dataframe.group_id)
    base = dataframe.drop_duplicates("group_id")

    def tensor(values):
        return torch.tensor(np.asarray(values), dtype=torch.float32)

    def normalized(cols):
        return tensor(base[["norm_" + c for c in cols]])

    segments = torch.stack([tensor(base.filter(regex=f"^{c}_[0-9]+$"))
                            for c in ["AMT", "duration", "lag"]], dim=-1)
    inputs = (normalized(features), normalized(time_features),
              tensor(base[["CLCR", "ALB", "Age"]]), segments,
              torch.tensor(index), tensor(dataframe.TAD))
    return inputs, tensor(dataframe.MTX)
