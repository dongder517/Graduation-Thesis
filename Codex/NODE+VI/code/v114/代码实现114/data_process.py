"""从原表重建事件。开发标签和固定评分标签有独立的读取边界。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
_cfg = json.loads((HERE / "config.json").read_text(encoding="utf8"))
SEED = _cfg["SEED"]
features = _cfg["features"]
_DATA = _cfg["data"]
DATA = HERE / _DATA["dir"]
RAW = DATA / "甲氨蝶呤.csv"
BASE = features + ["Gender", "H"]
LABS = ["CLCR","ALB","Cr","BUN","eGFR1","HCT"]
SEG = ["AMT", "duration", "lag"]
PLAN = [f"{key}_{i}" for key in SEG for i in range(3)]
QUERY = ["group_id", "TAD"] + BASE + PLAN


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hours(delta):
    return delta.dt.total_seconds() / 3600


def read_events():
    keys = ["ID", "ID2", "Date", "Time"]
    cols = keys + ["Date over", "Time over", "duration", "dose", "RATE", "AMT", "TAD"] + BASE + LABS
    df = pd.read_csv(RAW, encoding="gb18030", skiprows=range(1, 5), usecols=cols,
                     na_values=[" "], low_memory=False, skip_blank_lines=False)
    signature = df[keys].to_csv(index=False, lineterminator="\n").encode()
    require(hashlib.sha256(signature).hexdigest() == _DATA["event_sha256"], "事件清单或顺序改变")
    require(df.groupby("ID").ID2.nunique().eq(1).all(), "同一 ID 跨 ID2")
    df["patient"] = np.searchsorted(np.unique(df.ID2), df.ID2)
    df["stamp"] = pd.to_datetime(df.Date + " " + df.Time, format="mixed", errors="raise")
    require(not df.groupby("patient").stamp.diff().le(pd.Timedelta(0)).any(), "日期重复或倒序")
    dose = df.AMT.notna()
    require((dose ^ df.TAD.notna()).all(), "事件类型不明")
    for key in ["dose", "RATE", "duration", "Date over", "Time over"]:
        require(df[key].notna().equals(dose), f"{key} 与给药标记矛盾")
    return df, dose


def make_courses(df, dose):
    inf = df.loc[dose].copy()
    inf.duration = pd.to_numeric(inf.duration, errors="raise")
    vals = inf[["AMT", "duration", "RATE", "dose"] + BASE + LABS].to_numpy()
    require(np.isfinite(vals).all() and (vals > 0).all(), "给药量、时长或基线异常，禁止自动插补")
    require(inf.Gender.isin([1, 2]).all() and inf.groupby("patient").Gender.nunique().eq(1).all(),
            "性别编码不一致")
    require((inf.BSA2 - (.0061*inf.H + .0124*inf.BW - .0099)).abs().max() <= .0051, "BSA2 口径变动")
    clcr = (140-inf.Age)*inf.BW*88.4/(72*inf.Cr)*np.where(inf.Gender == 2, .85, 1.)
    require(((inf.CLCR-clcr).abs() <= .05001 + .005*clcr/(140-inf.Age)).all(), "CLCR 口径变动")
    require((inf.AMT - inf.dose*1e6/454.447).abs().max() <= .0051, "剂量单位不符")
    end = pd.to_datetime(inf["Date over"] + " " + inf["Time over"], format="mixed")
    rollover = end < inf.stamp
    require((end[rollover].dt.date == inf.stamp[rollover].dt.date).all(), "结束日期异常")
    inf["end"] = end + pd.to_timedelta(rollover.astype(int), unit="D")
    duration = hours(inf.end - inf.stamp)
    require((duration > 0).all() and (duration-inf.duration).abs().max() <= 1/60+1e-8
            and (duration-inf.AMT/inf.RATE).abs().max() <= 1/60+1e-8, "段长与剂量速率矛盾")
    inf["duration"] = duration
    gap = hours(inf.stamp - inf.groupby("patient").end.shift())
    inf["group_id"] = (gap.isna() | gap.gt(_DATA["gap_hours"])).cumsum()
    group = inf.groupby("group_id")
    inf["lag"] = hours(group.end.transform("max") - inf.end)
    inf["segment"] = group.cumcount()
    require(group.patient.nunique().eq(1).all() and inf.segment.max() == 2, "疗程分组异常")
    plan = inf.pivot(index="group_id", columns="segment", values=SEG)
    plan.columns = [f"{key}_{i}" for key, i in plan]
    base = inf.drop_duplicates("group_id").set_index("group_id")[BASE].join(plan[PLAN].fillna(0))
    obs = df.loc[~dose, ["patient", "stamp", "TAD"]].copy()
    obs["group_id"] = inf.group_id.reindex(df.index).groupby(df.patient).ffill().loc[obs.index].astype(int)
    require(obs.patient.eq(obs.group_id.map(group.patient.first())).all(), "采血跨患者")
    elapsed = hours(obs.stamp - obs.group_id.map(group.end.max()))
    require(elapsed.ge(0).all(), "查询尚未完成输注")
    discrepancy = (elapsed-obs.TAD).abs()
    require(np.flatnonzero(discrepancy.gt(2/60)).tolist() == [1304]
            and np.isclose(discrepancy.iloc[1304], 24.01), "出现未经复核的时间异常")
    obs["TAD"] = elapsed
    obs["year"] = obs.pop("stamp").dt.year
    obs["first_year"] = obs.patient.map(inf.groupby("patient").stamp.min().dt.year)
    obs["line"] = obs.index + 5  # 从零计物理行，含表头与四行说明
    obs["obs"] = np.arange(len(obs))
    return obs.join(base, on="group_id").reset_index(drop=True)


def observation_targets(lines):
    lines = np.asarray(lines, dtype=np.int64)
    require(len(lines) > 0 and np.all(np.diff(lines) > 0) and lines[0] >= 5, "标签行需有序且唯一")
    selected = set(lines)
    y = pd.read_csv(RAW, encoding="gb18030", usecols=["MTX"], skip_blank_lines=False,
                    skiprows=lambda i: i != 0 and i not in selected).MTX.to_numpy(float)
    require(len(y) == len(lines) and np.isfinite(y).all() and (y > 0).all(), "浓度异常，不能静默替换")
    return y


def partitions():
    df, dose = read_events()
    obs = make_courses(df, dose)
    fixed = obs.patient.isin(_DATA["test_ranks"])
    dev, test = obs.loc[~fixed].copy(), obs.loc[fixed].copy()
    require((len(dev), dev.patient.nunique(), len(test), test.patient.nunique()) == (5478, 675, 583, 76)
            and set(dev.patient).isdisjoint(test.patient), "分区错误")
    return dev, test


def load_and_clean_data():
    dev, test = partitions()
    dev["MTX"] = observation_targets(dev.line)
    for frame, name in [(dev, "tran_nn.csv"), (test, "test_nn.csv")]:
        frame.drop(columns="line").to_csv(DATA / name, index=False, lineterminator="\n")
    return read_table("tran_nn.csv"), read_table("test_nn.csv")


def read_table(name):
    return pd.read_csv(DATA / name, float_precision="round_trip", dtype={"year": "int32", "first_year": "int32"})


def fit_scaler(train):
    unique = train.drop_duplicates("group_id")[features]
    sd = unique.std(ddof=0)
    require((sd > 0).all(), "训练变量无变异")
    return unique.mean().tolist(), sd.tolist()


def split_and_normalize(frame, scaler):
    require(set(frame.columns) == set(QUERY), "只接受基线、疗程、给药和查询时间")
    require(np.isfinite(frame.to_numpy()).all() and frame.TAD.ge(0).all()
            and frame.Gender.isin([1, 2]).all() and (frame[features] > 0).all().all(), "输入无效")
    require(len(frame.drop_duplicates(["group_id"] + BASE + PLAN)) == frame.group_id.nunique(),
            "同一疗程输入不一致")
    x = frame.copy()
    mean, sd = map(np.asarray, scaler)
    x[["norm_" + c for c in features]] = (frame[features].to_numpy()-mean)/sd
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
    return (tensor(["norm_" + c for c in features]), tensor(["Age", "BSA2", "BSA_DuBois", "Gender"]),
            segments, torch.tensor(pd.factorize(f.group_id)[0]), torch.tensor(f.TAD.to_numpy()))


def create_dataset_tensors(frame, scaler):
    require(not frame.patient.isin(_DATA["test_ranks"]).any(), "训练包含测试患者")
    return create_inputs(frame[QUERY], scaler), torch.tensor(frame.MTX.to_numpy(), dtype=torch.float32)


if __name__ == "__main__":
    for table in load_and_clean_data():
        print(len(table), table.patient.nunique(), table.group_id.nunique())
