"""仅从评价器读取已冻结预测。按相同观测分离样本构成与训练设计的差异。"""
import sys
import numpy as np
import pandas as pd
from compare import O,align,groups,SEED,REPS,ARMS,PROFILES,sha

def ci(y,errors,patient):
    # 前一组为各臂向前减随机的平方误差差。后一组为相对基线的双重差分。
    _,idx=np.unique(patient,return_inverse=True)
    b=np.column_stack([np.bincount(idx,weights=c) for c in [np.ones_like(y),y,y*y,*errors.T]])
    n=len(b)
    rng=np.random.default_rng(SEED)
    samples=[]
    for start in range(0,REPS,64):
        size=min(64,REPS-start)
        ids=rng.integers(n,size=(size,n))+np.arange(size)[:,None]*n
        w=np.bincount(ids.ravel(),minlength=size*n).reshape(size,n)
        t=w@b
        ss=t[:,2]-t[:,1]**2/t[:,0]
        valid=ss>64*np.finfo(float).eps*t[:,2]
        samples.append(-t[valid,3:]/ss[valid,None])
    z=np.concatenate(samples)
    return np.quantile(z,[.025,.975],axis=0),len(z)

def run():
    assert __debug__ and sha(O/'预测冻结.csv')==sys.argv[1]
    lock=pd.read_csv(O/'预测冻结.csv',index_col='tag')
    rows=[]
    parts=[]
    for profile in PROFILES:
        fwd=align(profile,'t',lock)
        for design in ['r42','r43','r44']:
            complete=align(profile,design,lock)
            common=complete.set_index('obs').loc[fwd.obs].reset_index()
            for c in ['patient','group_id','TAD','MTX','multi','first']:
                np.testing.assert_array_equal(fwd[c],common[c])
            for key,mask in groups(fwd).items():
                if key not in ['all','0_6','6_15','gt15']:
                    continue
                f,s=fwd[mask],common[mask]
                y=f.MTX.to_numpy()
                ss=((y-y.mean())**2).sum()
                assert f.patient.nunique()>=5 and ss>0
                sq=lambda frame:(frame[ARMS].to_numpy()-y[:,None])**2
                a,b=sq(f),sq(s)
                diff=a-b
                d=np.column_stack([diff,diff[:,1:]-diff[:,[0]]])
                bounds,n=ci(y,d,f.patient.to_numpy())
                for j,arm in enumerate(ARMS):
                    r,m=1-a[:,j].sum()/ss,1-b[:,j].sum()/ss
                    delta=-d[:,j].sum()/ss
                    assert abs(r-m-delta)<1e-12
                    meta=dict(profile=profile,design=design,region=key,arm=arm)
                    row=dict(**meta,patients=f.patient.nunique(),n=len(y),SST=ss,forward_R2=r,
                             matched_R2=m,training_gap=delta,low95=bounds[0,j],high95=bounds[1,j],
                             valid=n,interaction=-d[:,j+len(ARMS)-1].sum()/ss if j else np.nan,
                             int_low95=bounds[0,j+len(ARMS)-1] if j else np.nan,int_high95=bounds[1,j+len(ARMS)-1] if j else np.nan)
                    if key=='all':
                        total=1-((complete[arm]-complete.MTX)**2).sum()/((complete.MTX-complete.MTX.mean())**2).sum()
                        row.update(full_R2=total,composition_gap=m-total,total_gap=r-total)
                    rows.append(row)
                    if design!='r42' or key not in ('all','6_15'):
                        continue
                    for multi in [False,True]:
                        ii=f.multi.to_numpy()==multi
                        people=f.patient[ii].nunique()
                        row=dict(**meta,multi=multi,patients=people,n=int(ii.sum()))
                        if people>=5:
                            row.update(forward_SSE=a[ii,j].sum(),matched_SSE=b[ii,j].sum(),
                                       forward_dSSE=(a[ii,j]-a[ii,0]).sum(),
                                       matched_dSSE=(b[ii,j]-b[ii,0]).sum(),
                                       training_contribution=-diff[ii,j].sum()/ss)
                        parts.append(row)
    for name,records in [('迁移差异',rows),('给药分层汇总',parts)]:
        pd.DataFrame(records).to_csv(O/(name+'.csv'),index=False,mode='x',na_rep='NA')

if __name__=='__main__':
    run()
