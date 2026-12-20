"""Run inside v23 to check that local optimization changes only the variational parameters."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import pandas as pd
from unittest.mock import patch
import torch
from data_process import SEED, _cfg, load_and_clean_data, split_and_normalize, create_dataset_tensors
from train import set_seed, train_phase2
from model import NeuroPK_Phase2

set_seed(SEED)
d,test=load_and_clean_data()
d=d[~d.ID2.isin(d.ID2.drop_duplicates().iloc[::5])]
d,_,_=split_and_normalize(d,d,test)
x=create_dataset_tensors(d)
m=NeuroPK_Phase2()
g=torch.tensor(pd.factorize(d.drop_duplicates("group_id").ID2)[0])
initial={k:v.detach().clone() for k,v in m.state_dict().items()}
before=torch.get_rng_state().clone()
seen=[]
orig=torch.optim.Adam


def inspect(params,*args,**kwargs):
    if isinstance(params[0],dict):
        assert torch.equal(before,torch.get_rng_state())
        assert all(torch.equal(v,initial[k]) for k,v in m.state_dict().items())
        assert all(p.requires_grad for p in m.parameters()) and m.training
        assert all(t.detach().abs().sum()>0 for t in params[1]["params"])
        seen.append(True)
    return orig(params,*args,**kwargs)


with patch.object(torch.optim,"Adam",inspect),patch.dict(_cfg["train_phase2"],epochs=1):
    fitted=train_phase2(m,x,g)
assert seen==[True]
assert set(fitted.state_dict())==set(initial)
print("PASS local movement, frozen network, restored RNG, no local posterior in saved model")
