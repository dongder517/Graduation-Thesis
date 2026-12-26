"""Check source group coding and reference clearance with no access to test concentrations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import data_process as dp
import torch
from model import NeuroPK_Phase2
d=dp.load_and_clean_data()[0].drop_duplicates("group_id")
f=d.CLCR*d.Cr*72/(88.4*(140-d.Age)*d.BW)
assert set(d.Gender)=={1.,2.}
assert max(abs(f-(1.-.15*(d.Gender==2)))) < .002
inputs=dp.create_inputs(dp.split_and_normalize(d,d.drop(columns="MTX"))[0])
cl=NeuroPK_Phase2().net.typical(inputs[1]).exp()[:,0]
ref=4.52*(d.Cr/(88.4*.74))**(-.49)*(d.Age/58)**(-.18)*(d.BSA2/1.73)**.23*(1.-.16*(d.Gender==2))
torch.testing.assert_close(cl,torch.tensor(ref.to_numpy(),dtype=torch.float32))
print("PASS demographic coding and clinical reference",len(d))
