"""核实冻结的训练结果中新增标量已更新。只读取权重，不读取输入或浓度。"""
import csv
from pathlib import Path
import hashlib
import math
import torch

o = Path(__file__).resolve().parent
v = o.parents[1]/'code/v155/代码实现155'
manifest = o/'预测冻结.csv'
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == (o/'runtime/frozen.sha256').read_text().split()[0]
table = {r["tag"]:r for r in csv.DictReader(manifest.open())}
out = []
for tag,row in table.items():
    if "_N_" not in tag or tag.endswith("_control"):
        continue
    path = v/"model"/(tag+".pt")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["weights"]
    assert row['initial']==table[tag.replace("_N_", "_D_")]["initial"]
    state = torch.load(path, weights_only=True,map_location='cpu')
    assert state["task"]==tag
    gamma = state["state"]["net.age_v1"].item()
    assert math.isfinite(gamma) and gamma != 0.
    out.append(dict(tag=tag, gamma=gamma, direct_ratio_1p5=1.5**gamma))
assert len(out)==36
with (o/"斜率核验.csv").open("x") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(out)
