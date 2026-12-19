# ==============================================================
# data_process.py —— 数据读取、清洗、划分、标准化、张量构建
# ==============================================================
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

with open(Path(__file__).parent / 'config.json', 'r', encoding='utf-8') as f:
    _cfg = json.load(f)

SEED = _cfg['SEED']
features = _cfg['features']
raw_features = _cfg['raw_features']
time_features = _cfg['time_features']
target_conc = _cfg['target_conc']
target_pk = _cfg['target_pk']
_DATA = _cfg['data']

norm_features = [f'norm_{c}' for c in features]
norm_time_features = [f'norm_{c}' for c in time_features]


def load_and_clean_data():
    """读取原始 CSV，筛选、分组、取对数，返回清洗后的 DataFrame 和 PK 统计。"""
    print("\n[Step 1] Loading and cleaning data...")
    df_train = pd.read_csv(_DATA['train_csv'])
    df_test = pd.read_csv(_DATA['test_csv'])

    train_full_df = df_train[['ID'] + raw_features + features + target_conc + target_pk].copy()
    test_df = df_test[['ID'] + raw_features + features + target_conc + target_pk].copy()

    threshold = _DATA['mtx_threshold']
    log_eps = _DATA['log_eps']

    train_full_df = train_full_df[train_full_df['MTX'] <= threshold]
    test_df = test_df[test_df['MTX'] <= threshold]

    train_full_df["group_id"] = train_full_df.groupby(
        ["ID", "AMT_TOTAL", "duration_TOTAL"]).ngroup() + 1
    test_df["group_id"] = test_df.groupby(
        ["ID", "AMT_TOTAL", "duration_TOTAL"]).ngroup() + 1

    train_full_df['ln_MTX'] = np.log(train_full_df['MTX'] + log_eps)
    test_df['ln_MTX'] = np.log(test_df['MTX'] + log_eps)

    for col in target_pk:
        train_full_df[f'ln_{col}'] = np.log(train_full_df[col] + log_eps)
        test_df[f'ln_{col}'] = np.log(test_df[col] + log_eps)

    pk_min_vals = train_full_df[target_pk].min().values
    pk_max_vals = train_full_df[target_pk].max().values
    PK_STATS = {'min': pk_min_vals, 'max': pk_max_vals}

    return train_full_df, test_df, PK_STATS


def split_and_normalize(train_full_df, test_df):
    """按 group_id 划分 train/val，中位数填充缺失，标准化静态/动态特征。"""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=_DATA['test_size'], random_state=SEED
    )
    train_idxs, val_idxs = next(splitter.split(train_full_df, groups=train_full_df['group_id']))

    train_df = train_full_df.iloc[train_idxs].copy()
    val_df = train_full_df.iloc[val_idxs].copy()

    for col in features:
        median_val = train_df[col].median()
        train_df[col] = train_df[col].fillna(median_val)
        val_df[col] = val_df[col].fillna(median_val)
        test_df[col] = test_df[col].fillna(median_val)

    scaler_static = StandardScaler()
    scaler_dyn = StandardScaler()

    train_df[norm_features] = scaler_static.fit_transform(train_df[features])
    val_df[norm_features] = scaler_static.transform(val_df[features])
    test_df[norm_features] = scaler_static.transform(test_df[features])

    train_df[norm_time_features] = scaler_dyn.fit_transform(train_df[time_features].fillna(0))
    val_df[norm_time_features] = scaler_dyn.transform(val_df[time_features].fillna(0))
    test_df[norm_time_features] = scaler_dyn.transform(test_df[time_features].fillna(0))

    return train_df, val_df, test_df


def create_dataset_tensors(dataframe, max_len_global):
    """将 DataFrame 转换为定长 TensorDataset（静态/动态/PK/浓度/掩码）。"""
    unique_ids = dataframe['group_id'].unique()
    N = len(unique_ids)

    t_static = torch.zeros((N, len(features)), dtype=torch.float32)
    t_dyn_norm = torch.zeros((N, len(time_features)), dtype=torch.float32)
    t_dyn_raw = torch.zeros((N, len(raw_features), max_len_global), dtype=torch.float32)

    t_pk_raw = torch.zeros((N, 4), dtype=torch.float32)
    t_pk_log = torch.zeros((N, 4), dtype=torch.float32)
    t_conc_raw = torch.zeros((N, max_len_global, 1), dtype=torch.float32)
    t_conc_log = torch.zeros((N, max_len_global, 1), dtype=torch.float32)
    t_mask = torch.zeros((N, max_len_global, 1), dtype=torch.float32)

    grouped = dataframe.groupby('group_id')
    pk_log_cols = [f'ln_{c}' for c in target_pk]

    for i, uid in enumerate(unique_ids):
        sub = grouped.get_group(uid)
        curr = len(sub)
        t_static[i] = torch.tensor(sub[norm_features].iloc[0].values)
        t_dyn_norm[i] = torch.tensor(sub[norm_time_features].iloc[0].values)
        t_dyn_raw[i, :, :curr] = torch.tensor(sub[raw_features].values.T)
        t_pk_raw[i] = torch.tensor(sub[target_pk].iloc[0].values)
        t_pk_log[i] = torch.tensor(sub[pk_log_cols].iloc[0].values)
        t_conc_raw[i, :curr, 0] = torch.tensor(sub['MTX'].values)
        t_conc_log[i, :curr, 0] = torch.tensor(sub['ln_MTX'].values)
        t_mask[i, :curr, 0] = 1.0

    return TensorDataset(t_static, t_dyn_norm, t_dyn_raw, t_pk_raw, t_pk_log,
                         t_conc_raw, t_conc_log, t_mask)


def build_dataloaders(train_df, val_df, test_df, train_full_df, test_df_raw, BATCH_SIZE=None):
    """构建 train/val/test 三个 DataLoader。"""
    if BATCH_SIZE is None:
        BATCH_SIZE = _DATA['batch_size']

    global_max_len = max(train_full_df.groupby('group_id').size().max(),
                         test_df_raw.groupby('group_id').size().max())
    train_dataset = create_dataset_tensors(train_df, global_max_len)
    val_dataset = create_dataset_tensors(val_df, global_max_len)
    test_dataset = create_dataset_tensors(test_df, global_max_len)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader