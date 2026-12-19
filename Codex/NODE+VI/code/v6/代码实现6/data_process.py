"""原始输注事件和固定的患者隔离划分。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

_cfg = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf8"))
SEED = _cfg["SEED"]
features = _cfg["features"]
labs = _cfg["labs"]
time_features = _cfg["time_features"]
_DATA = _cfg["data"]
DATA = Path(__file__).parent / _DATA["dir"]


def observation_targets(indices):
    # 位置与剂量事件由 AMT 列决定。按原表行号仅解析请求的观测。
    dose = pd.read_csv(DATA / "甲氨蝶呤.csv", encoding="gb18030", skiprows=range(1, 5),
                       usecols=["AMT"]).AMT
    positions = np.flatnonzero(dose.isna())[indices] + 5
    selected = set(positions)
    values = pd.read_csv(DATA / "甲氨蝶呤.csv", encoding="gb18030",
                         skiprows=lambda i: i != 0 and i not in selected, usecols=["MTX"])
    if len(values) != len(indices) or not values.MTX.gt(0).all():
        raise ValueError("观测清单或目标列异常")
    return values.MTX.to_numpy()[np.argsort(np.argsort(positions))]


def prior_chemistry(obs, labs_at_draw):
    """对每个给药起点冻结数据，只纳入更早疗程的非药物生化指标。"""
    cutoff = pd.Timedelta(hours=_DATA["lab_delay"])
    courses = obs[["ID2", "group_id", "start"]].drop_duplicates().sort_values("start")
    query = courses.assign(cutoff=courses.start - cutoff)
    for name, lab, mask in [
        ("cr_early", "Cr", obs.TAD < 24),
        ("cr_late", "Cr", obs.TAD.between(24, 72)),
        ("ast_response", "AST", obs.TAD <= 72),
    ]:
        source = obs.loc[mask, ["ID2", "group_id", "stamp"]].copy()
        source["ratio"] = labs_at_draw.loc[mask, lab] / obs.loc[mask, lab]
        summary = source.groupby(["ID2", "group_id"], as_index=False).agg(
            stamp=("stamp", "max"), ratio=("ratio", "mean")).dropna().sort_values("stamp")
        groups = summary.groupby("ID2")
        summary["value"] = groups.ratio.cumsum() / (groups.cumcount() + 1)
        link = pd.merge_asof(query, summary, left_on="cutoff", right_on="stamp",
                             by="ID2", direction="backward", suffixes=("", "_source"))
        if (link.group_id_source >= link.group_id).any():
            raise ValueError("存在越界的化验记录")
        obs[name] = obs.group_id.map(link.set_index("group_id").value).fillna(1.0)


def load_and_clean_data():
    cols = ["ID2", "Date", "Time", "duration", "AMT", "TAD"] + features + labs
    df = pd.read_csv(DATA / "甲氨蝶呤.csv", encoding="gb18030", skiprows=range(1, 5),
                     usecols=cols, low_memory=False)
    df["stamp"] = pd.to_datetime(df.Date + " " + df.Time, format="mixed")
    dose = df.AMT.notna()
    if not (dose ^ df.TAD.notna()).all() or df.groupby("ID2").stamp.diff().dt.total_seconds().lt(0).any():
        raise ValueError("需要按患者时间顺序排列的给药和采样事件")
    inf = df.loc[dose].copy()
    inf["duration"] = inf.duration.astype(float)
    if not (inf[["duration", "AMT"]] > 0).all().all():
        raise ValueError("非正输注量或时长")
    inf["end"] = inf.stamp + pd.to_timedelta(inf.duration, unit="h")
    gap = (inf.stamp - inf.groupby("ID2").end.shift()).dt.total_seconds() / 3600
    inf["group_id"] = (inf.ID2.ne(inf.ID2.shift()) | gap.gt(_DATA["gap_hours"])).cumsum()
    group = inf.groupby("group_id")
    inf["lag"] = ((group.end.transform("last") - inf.end).dt.total_seconds() / 3600).clip(lower=0)
    inf["segment"] = group.cumcount()
    plan = inf.pivot(index="group_id", columns="segment", values=["AMT", "duration", "lag"])
    plan.columns = [f"{key}_{i}" for key, i in plan.columns]
    base = inf.drop_duplicates("group_id").set_index("group_id")[features + labs].join(plan.fillna(0))
    base["start"] = group.stamp.first()
    base[time_features] = group[["AMT", "duration"]].sum()

    person = group.ID2.first()
    base["course"] = base.groupby(person).cumcount() + 1
    base["cr_ratio"] = base.Cr / base.groupby(person).Cr.transform("first")
    base["dose_ratio"] = base.AMT_TOTAL / base.groupby(person).AMT_TOTAL.transform("first")
    base["dose_bsa"] = base.AMT_TOTAL / base.BSA2
    base["fraction"] = base.AMT_0 / base.AMT_TOTAL
    base["rate"] = base.AMT_TOTAL / base.duration_TOTAL
    base["hour"] = base.start.dt.hour + base.start.dt.minute / 60

    obs = df.loc[~dose, ["ID2", "TAD", "stamp"]].copy()
    obs["group_id"] = inf.group_id.reindex(df.index).groupby(df.ID2).ffill().loc[obs.index].astype(int)
    if (obs.stamp + pd.Timedelta(minutes=2) < obs.group_id.map(group.end.max())).any() or not (obs.TAD >= 0).all():
        raise ValueError("无有效的停滴后时间")
    obs = obs.join(base, on="group_id").reset_index(drop=True)
    prior_chemistry(obs, df.loc[~dose, ["Cr", "AST"]].reset_index(drop=True))
    moment = (inf.AMT * (inf.lag + 0.5 * inf.duration)).groupby(inf.group_id).sum()
    obs["effective_time"] = obs.TAD + obs.group_id.map(moment) / obs.AMT_TOTAL
    obs["dose_time"] = obs.TAD + obs.duration_TOTAL
    # 只读取原始观测位置和患者键，不读取派生表中的标签、协变量或 PK 参数。
    manifest = pd.read_csv(DATA / "test_nn.csv", usecols=[0, 3])
    idx = manifest.iloc[:, 0].to_numpy()
    if not manifest.ID2.equals(obs.loc[idx, "ID2"].reset_index(drop=True)) or len(set(idx)) != len(idx):
        raise ValueError("测试清单与原始表不一致")
    test_df = obs.loc[idx].copy()
    train_full_df = obs.loc[~obs.ID2.isin(test_df.ID2)].copy()
    train_full_df["MTX"] = observation_targets(train_full_df.index)
    return train_full_df, test_df


def split_and_normalize(train_df, val_df, test_df):
    frames = [df.copy() for df in (train_df, val_df, test_df)]
    cols = features + time_features + labs
    fit = frames[0].drop_duplicates("group_id")[cols]
    median = fit.median()
    scaler = StandardScaler().fit(fit.fillna(median))
    for frame in frames:
        frame[cols] = frame[cols].fillna(median)
        frame[["norm_" + c for c in cols]] = scaler.transform(frame[cols])
    return frames


def create_inputs(dataframe):
    """仅使用给药段、基线及查询时间，可不提供 MTX。"""
    index, _ = pd.factorize(dataframe.group_id)
    base = dataframe.drop_duplicates("group_id")

    def tensor(values):
        return torch.tensor(np.ascontiguousarray(values), dtype=torch.float32)

    def normalized(cols):
        return tensor(base[["norm_" + c for c in cols]])

    segments = torch.stack([tensor(base.filter(regex=f"^{c}_[0-9]+$"))
                            for c in ["AMT", "duration", "lag"]], dim=-1)
    inputs = (normalized(features), normalized(time_features),
              tensor(base[["CLCR", "ALB", "Age"]]), segments,
              torch.tensor(index), tensor(dataframe.TAD))
    return inputs


def create_dataset_tensors(dataframe):
    return create_inputs(dataframe), torch.tensor(dataframe.MTX.to_numpy(copy=True), dtype=torch.float32)
