"""独立准备诊断。只汇总输入覆盖，不读取标签列，不为训练或推理写参数。"""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
O=Path(__file__).resolve().parent
D=O.parents[1]/"code/v172/代码实现172/data"
plan=pd.read_csv(O/'分折.csv',index_col='fold')
cols=['TAD','Age','BW','H','BSA2','CLCR','ALB','Cr','eGFR1','HCT','BUN','Gender','span','multi','shape','dose']

def read(fold,role):
    f=D/'full'/f'{fold}.{role}.csv'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==plan.loc[fold,'full_'+role]
    x=pd.read_csv(f,usecols=lambda c:c not in ['MTX','patient','era'],float_precision='round_trip')
    assert 'MTX' not in x and 'patient' not in x
    a,d,g=[x[[f'{k}_{i}' for i in range(3)]].to_numpy() for k in ('AMT','duration','lag')]
    span=(d+g).max(1)
    x['dose']=a.sum(1)
    x['span']=span
    x['multi']=(a[:,1]>0).astype(int)
    x['shape']=2*((g+d/2)*a).sum(1)/x.dose/span-1
    return x

def subset(x,region):
    if region=='0_6':
        return x[x.TAD.le(6)]
    if region=='6_15':
        return x[x.TAD.gt(6)&x.TAD.le(15)]
    return x

def run():
    rows=[]
    for fold in plan.index:
        tr,va=[read(fold,k) for k in ('fit','query')]
        for region in ['all','0_6','6_15']:
            a,b=[subset(f,region) for f in [tr,va]]
            for c in cols:
                x,y=[(f if c=='TAD' else f.drop_duplicates('group_id'))[c] for f in [a,b]]
                r=dict(fold=fold,region=region,field=c,train=len(x),held=len(y))
                # 保守屏蔽小窗，严禁在统计汇总中保存任一查询行。
                if min(len(x),len(y))>=10:
                    sd=np.sqrt((x.var()+y.var())/2)
                    r.update(smd=(y.mean()-x.mean())/sd if sd>0 else np.nan,
                             outside_pct=100*(~y.between(x.min(),x.max())).mean(),
                             train_median=x.median(),held_median=y.median())
                rows.append(r)
    pd.DataFrame(rows).to_csv(O/'输入覆盖.csv',mode='x',index=False,na_rep='NA')

if __name__=='__main__':
    run()
