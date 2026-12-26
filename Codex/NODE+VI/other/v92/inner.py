"""Exercise all real development partitions including induced missing values without training."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load,splits
import train
from data_process import features,split_and_normalize
d=load()
counts=0
for a,b in splits(d):
    raw=d.iloc[a].copy()
    raw.loc[raw.index[::11],"ALB"]=np.nan
    f=split_and_normalize(raw,d.iloc[b].drop(columns="MTX"))[0]
    ref=set(raw.ID2)
    seen=[]
    def verify(fold):
        assert set(fold.ID2)<ref
        original=raw.loc[fold.index].drop_duplicates("group_id")
        assert fold.ALB.notna().all()
        missing=original.ALB.isna()
        np.testing.assert_allclose(fold.loc[original.index[missing],"ALB"],original.ALB.median())
        seen.append(set(fold.ID2))
        return fold
    def fictitious(model,g):
        assert not {"MTX","7-OH MTX"} & set(g)
        assert set(g.ID2)==ref-set(model.ID2)
        assert not set(g.ID2)&set(d.iloc[b].ID2)
        return g.index.to_numpy()
    with patch.object(train,"fit_trajectory",verify),patch.object(train,"create_inputs",lambda x:x),patch.object(train,"trajectory",fictitious):
        np.testing.assert_array_equal(train.crossfit(f),f.index)
    assert len(seen)==3
    counts+=len(seen)
print("PASS patient disjoint inner partitions and imputation",counts)
