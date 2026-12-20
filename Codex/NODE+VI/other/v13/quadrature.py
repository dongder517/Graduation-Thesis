"""Run from code/v13/代码实现13. Uses only development courses."""
import sys
from pathlib import Path
from itertools import product
sys.path.insert(0,str(Path.cwd()))

import torch
from scipy.special import roots_hermitenorm
from data_process import load_and_clean_data, split_and_normalize, create_inputs, SEED
from model import NeuroPK_Phase2
from predict import prior_mean

torch.set_num_threads(1)
torch.manual_seed(SEED)
model = NeuroPK_Phase2().eval()
n = 0
for powers in product(range(6), repeat=4):
    if sum(powers)>5:
        continue
    n += 1
    expected = 0 if any(k%2 for k in powers) else 3**powers.count(4)
    val = (model.nodes[0]**torch.tensor(powers)).prod(1) @ model.weights
    assert abs(val.item()-expected) < 1e-6
print("moments passed", n)
d,_ = load_and_clean_data()
sample = d.iloc[::13]
frame = split_and_normalize(d,sample,sample)[1]
x = create_inputs(frame)
mean = prior_mean(model, x)
mean.mean().backward()
assert torch.isfinite(model.net.head.weight.grad).all() and model.net.head.weight.grad.norm() > 0
with torch.no_grad():
    nodes,w = roots_hermitenorm(5)
    u = torch.tensor(nodes,dtype=torch.float32)
    v = torch.tensor(w/w.sum(),dtype=torch.float32)
    target = model(x,torch.cartesian_prod(*([u]*4))[None]) @ torch.cartesian_prod(*([v]*4)).prod(1)
    for size in [8,64,25]:
        if size==25:
            m=mean
        else:
            z=torch.randn(size//2,4,generator=torch.Generator().manual_seed(SEED))
            z=torch.cat([z,-z])
            print(size, "second", (z.T@z/size).numpy().round(3), "fourth", (z**4).mean(0))
            m=model(x,z[None]).mean(1)
        print(size, len(m), "RMSE", ((m-target).square().mean().sqrt().item()),
              "mean abs log error", (m.log()-target.log()).abs().mean().item())
