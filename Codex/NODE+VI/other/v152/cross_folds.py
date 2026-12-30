"""冻结后复核五轮输入。只解析身份键、时间与查询白名单，逐表摘要核对不输出逐行信息。"""
from pathlib import Path
import numpy as np
import pandas as pd
import json,hashlib
o=Path(__file__).resolve().parent
base=o.parents[1]
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def digest_ids(v):
    return hashlib.sha256(np.asarray(v,dtype='<i8').tobytes()).hexdigest()
manifest_sha='311dd5861da1473aaad0f39d7f042dcbb54bf99a4b8f633ae8162650dcf0d177'
anchor=None
counts=[]
for i in range(148,153):
    p=base/f"code/v{i}/代码实现{i}"
    a=base/f'other/v{i}'
    assert (a/'开发评价.md').exists()
    assert sha(a/'分折.csv')==manifest_sha
    plan=pd.read_csv(a/'分折.csv',index_col='fold')
    assert len(plan)==18 and plan.index.is_unique
    d=p/'data'
    assert sha(d/'tran_nn.csv')=='2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020'
    forbidden=set(json.loads((p/'config.json').read_text())['data']['test_ranks'])
    if anchor is None:anchor=forbidden
    assert len(forbidden)==76 and forbidden==anchor
    src=pd.read_csv(d/'tran_nn.csv',usecols=['patient','group_id','TAD','year','first_year','obs'],float_precision='round_trip')
    assert not set(src.patient)&forbidden
    assert src.obs.is_unique and src.patient.nunique()==675
    m=src.set_index(['group_id','TAD'])
    assert m.index.is_unique
    checks=0
    years=[]
    for k,r in plan.iterrows():
        labels=d/'private'/(k+'.csv')
        assert sha(labels)==r.held
        held=pd.read_csv(labels,usecols=['patient','group_id','TAD','obs','year'],float_precision='round_trip')
        assert digest_ids(held.obs)==r.query_obs
        va=m.loc[pd.MultiIndex.from_frame(held[['group_id','TAD']])]
        assert np.array_equal(va[['obs','patient','year']].values,held[['obs','patient','year']].values)
        for profile in ('full','reduced'):
            q=d/profile/(k+'.query.csv')
            f=d/profile/(k+'.fit.csv')
            assert sha(q)==r[profile+'_query'] and sha(f)==r[profile+'_fit']
            header=set(pd.read_csv(q,nrows=0))
            whitelist=set(['group_id','TAD','Age','BSA2','BW','Gender','H']+[f'{c}_{j}' for j in range(3) for c in ['AMT','lag','duration']])
            if profile=='full':
                whitelist.update(['CLCR','ALB','Cr','BUN','eGFR1','HCT'])
            assert header==whitelist
            query=pd.read_csv(q,usecols=['group_id','TAD'],float_precision='round_trip')
            assert np.array_equal(query[['group_id','TAD']].values,held[['group_id','TAD']].values)
            train=pd.read_csv(f,usecols=['patient','group_id','TAD'],float_precision='round_trip')
            a1=m.loc[pd.MultiIndex.from_frame(train[['group_id','TAD']])]
            assert digest_ids(a1.obs)==r.fit_obs and np.array_equal(train.patient.values,a1.patient.values)
            assert not set(held.patient)&set(train.patient)
            assert not set(held.group_id)&set(train.group_id)
            assert not set(held.obs)&set(a1.obs)
            assert len(train)==r.train_n and len(query)==r.val_n
            if k.startswith('t'):
                start=int(k[1:])
                assert a1.year.max()<start
                assert va.year.between(start,start+1).all() and va.first_year.between(start,start+1).all()
                years.append(int(start-a1.year.max()))
            checks+=1
    assert checks==36 and len(years)==6
    print(i,checks,'all input and isolation checks passed, min forward year difference',min(years))
    counts.append(dict(version=i,fold_inputs=checks,old_keys_present=0,patient_intersection=0,
                       course_intersection=0,observation_intersection=0,forbidden_fields=0,
                       smallest_calendar_year_gap=min(years)))
pd.DataFrame(counts).to_csv(o/'五轮分折核验.csv',index=False,mode='x')
