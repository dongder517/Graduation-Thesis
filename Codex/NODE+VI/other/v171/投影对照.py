"""仅比较 v170/171/172 已冻结权重和开发评价。"""
from pathlib import Path
import pandas as pd,numpy as np,torch,sys,hashlib
sys.path.insert(0,str(Path('other/v168').resolve()))
from 误差诊断 import load,sha
from 同观测复算 import summarize
i=int(sys.argv[1])
assert i in (171,172)
def version(i):
    return (Path(f"code/v{i}/代码实现{i}"),pd.read_csv(f"other/v{i}/预测冻结.csv",index_col="tag"))
v,t=version(i)
d,m=version(170)
count=0
for tag,row in t.loc[t.index.str.contains('_N_')].iterrows():
    states=[]
    for root,lock in [(d,m),(v,t)]:
        a=root/f"model/{tag}.pt"
        assert sha(a)==lock.loc[tag,'weights']
        states.append(torch.load(a,map_location='cpu',weights_only=True)['state'])
    old,new=states
    assert set(new)==set(old)|({'net.shift'} if i==171 else set())
    assert all(torch.equal(old[k],new[k]) for k in old if k not in ('net.head.bias','net.velocity.bias'))
    count+=1
assert count==38
r=[]
for profile in ['full','reduced']:
    for design in ['t','r42']:
        a=load(170,profile,design)
        b=load(i,profile,design)
        pd.testing.assert_frame_equal(a.drop(columns='p'),b.drop(columns='p'),check_exact=True)
        b['ref']=a.p
        for name,mask in [('all',b.TAD>=0),('0_6',b.TAD<=6),('6_15',(b.TAD>6)&(b.TAD<=15)),('gt15',b.TAD>15)]:
            r.append(summarize(b[mask],profile,design,name))
z=pd.DataFrame(r)
z['checked']=count
z.to_csv(f"other/v{i}/相对v170.csv",index=False,mode='x')
print(z.query("profile=='full' and design=='t'")[['window','dSSE','dR2','dH','dMAPE']].round(6).to_string(index=False))
