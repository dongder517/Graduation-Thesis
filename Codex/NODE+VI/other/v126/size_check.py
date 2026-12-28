"""只汇总体型公式差值，无预测、浓度解析、文件回填或数据导出。"""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
o=Path(__file__).resolve().parent
p=o.parents[1]/'code/v126/代码实现126/data/tran_nn.csv'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020'
f=pd.read_csv(p,usecols=['H','BW','BSA2','group_id'],float_precision='round_trip')
assert len(f)==5478 and f.groupby('group_id').nunique().eq(1).all().all()
u=f.drop_duplicates('group_id')
assert len(u)==3049
h,w,b=u.H,u.BW,u.BSA2
rows=[]
for name,value in [('local',.0061*h+.0124*w-.0099),('WeiEq1',.0061*h+.0128*w-.1529),
                   ('DuBois',.007184*h**.725*w**.425)]:
    delta=value-b
    assert value.gt(0).all()
    rows.append(dict(formula=name,courses=len(u),median_delta=delta.median(),median_abs=abs(delta).median(),
                  max_abs=abs(delta).max(),median_ratio=(value/b).median(),p95_abs=abs(delta).quantile(.95)))
table=pd.DataFrame(rows)
assert table.iloc[0].max_abs<.0051
table.to_csv(o/'体表面积核对.csv',index=False,mode='x')
print(table.to_string(index=False))
