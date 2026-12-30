"""冻结后独立逐行复算。直接展开患者簇，复核判定，计算固定预测扰动的代数上界。"""
import csv
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent
V=O.parents[1]/'code/v151/代码实现151'
D=V/'data'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert __debug__ and digest(O/'预测冻结.csv')==sys.argv[1]
    plan=pd.read_csv(O/'分折.csv',index_col='fold')
    lock=pd.read_csv(O/'预测冻结.csv',index_col='tag')
    result=pd.read_csv(O/'分层指标.csv').query('fold=="pooled" and weight=="obs" and region=="all"')
    result=result.set_index(['profile','design','arm'])
    limits=pd.read_csv(O/'配对区间.csv').set_index(['profile','design','region','arm','metric'])
    gate=pd.read_csv(O/'判定.csv').set_index(['profile','design','arm'])
    diag=pd.read_csv(O/'盲诊断.csv')
    arms=['base','D','X','N']
    mcount=len(arms)-1
    extra=pd.read_csv(O/'相对D.csv').set_index(['profile','design','region','contrast','metric'])
    envelopes=[]
    diagnostics=[]
    pooled=pd.read_csv(O/"分层指标.csv").query('fold=="pooled" and weight=="obs"')
    pooled=pooled.set_index(["profile","design","region","arm"])
    for profile in ['full','reduced']:
        for design in ['r42','r43','r44','t']:
            parts=[]
            for fold,r in plan.loc[plan.index.str.startswith(design)].iterrows():
                truth=D/'private'/(fold+'.csv')
                assert digest(truth)==r.held
                with truth.open() as fd:
                    f=pd.DataFrame(list(csv.DictReader(fd)))
                obs=f.obs.to_numpy('<i8')
                assert hashlib.sha256(obs.tobytes()).hexdigest()==r.query_obs
                for a in arms:
                    key=profile+'_'+a+'_'+fold
                    p=D/'pred'/(key+'.npy')
                    assert digest(p)==lock.loc[key,'prediction'] and lock.loc[key,'obs']==r.query_obs
                    q=np.load(p,allow_pickle=False)
                    assert len(f)==len(q)
                    f[a],f[a+'l'],f[a+'u']=q.T
                parts.append(f)
            g=pd.concat(parts,ignore_index=True)
            assert g.obs.is_unique
            y,t,patient=[g[k].to_numpy(float) for k in ['MTX','TAD','patient']]
            assert not np.array_equal(g["X"].values,g["D"].values)
            for region,mask in {"all":t>=0,"0_6":t<=6,"6_15":(t>6)&(t<=15),"gt15":t>15,"gt84":t>84}.items():
                yy=y[mask]
                for a in arms:
                    pp=g[a].to_numpy()[mask]
                    q=pp/yy
                    miss=(q<=.5)|(q>=2.)
                    ref=g.D.to_numpy()[mask]/yy
                    prev=(ref<=.5)|(ref>=2.)
                    se=(pp-yy)@(pp-yy)
                    st=(yy-yy.mean())@(yy-yy.mean())
                    gain=(prev & ~miss).sum()
                    lost=(miss & ~prev).sum()
                    assert gain-lost==prev.sum()-miss.sum()
                    under=np.maximum(1-q,0).mean()*100
                    over=np.maximum(q-1,0).mean()*100
                    row=pooled.loc[profile,design,region,a]
                    np.testing.assert_allclose([1-se/st,100*(~miss).mean(),under+over,se,st],
                        row[["R2","H","MAPE","SSE","SST"]].to_numpy(float),rtol=1e-10,atol=1e-8)
                    diagnostics.append(dict(profile=profile,design=design,region=region,arm=a,
                        n=len(q),low=sum(q<=.5),high=sum(q>=2.),gained_D=gain,lost_D=lost,
                        under=under,over=over,r_squared_corr=np.corrcoef(pp,yy)[0,1]**2,
                        median_ratio=np.median(q),below_D=sum(q<ref),above_D=sum(q>ref)))
            ss=np.sum((y-y.mean())**2)
            for a in arms:
                p=g[a].to_numpy()
                e=p-y
                inside=(g[a+'l']<=y)&(y<=g[a+'u'])
                metrics=[1-e@e/ss,100*np.mean((2*p>y)&(p<2*y)),100*np.mean(abs(e)/y),
                         abs(e).mean(),100*np.median(abs(e)/y),100*inside.mean()]
                row=result.loc[profile,design,a]
                np.testing.assert_allclose(metrics,row[['R2','H','MAPE','MAE','MDAPE','PI95']].to_numpy(float),atol=1e-10)
            if profile=='full':
                tmp=diag[(diag.arm=='base')&(diag.profile=='full')&diag.fold.str.startswith(design)]
                assert tmp.n.sum()==len(g)
                e=np.linalg.norm(g.base-y)
                for key in ['time','shape','mask']:
                    radius=tmp['mask_sse' if key=='mask' else key+'_L2sq'].sum()**.5
                    envelopes.append(dict(design=design,type=key,n=len(y),radius_L2=radius,initial_R2=1-e*e/ss,
                                          lower=1-(e+radius)**2/ss,upper=1-max(0,e-radius)**2/ss))
            if design not in ('r42','t'):
                continue
            ids=np.unique(patient)
            rows=[np.flatnonzero(patient==i) for i in ids]
            base=g.base.to_numpy()
            sq=(base-y)**2
            ps=g[arms[1:]].to_numpy().T
            diff=sq[None]-(ps-y[None])**2
            gain=np.vstack([diff,100*(((2*ps>y)&(ps<2*y)).astype(float)-((2*base>y)&(base<2*y))),
                            100*(abs(ps-y)-abs(base-y))/y])
            rng=np.random.default_rng(20261226)
            all_stats=[]
            for i in range(5000):
                k=np.concatenate([rows[j] for j in rng.choice(len(ids),len(ids),replace=True)])
                target=y[k]
                values=gain[:,k].sum(1)
                values[:mcount]/=((target-target.mean())**2).sum()
                values[mcount:]/=len(k)
                all_stats.append(values)
            qs=np.percentile(all_stats,[1.25,2.5,97.5,98.75],axis=0)
            for j,a in enumerate(arms[1:]):
                for idx,m in enumerate(['R2','H','MAPE']):
                    row=limits.loc[profile,design,'all',a,m]
                    assert int(row.valid)==5000
                    np.testing.assert_allclose(row[['low975','low95','high95','high975']].to_numpy(float),
                                               qs[:,mcount*idx+j],rtol=1e-8,atol=1e-9)
                keep=[]
                for i in ids:
                    mask=patient!=i
                    z=y[mask]
                    keep.append((diff[j,mask].sum()/np.square(z-z.mean()).sum(),-diff[j,mask&(t<=15)].sum()))
                r=gate.loc[profile,design,a]
                np.testing.assert_allclose([r.min_remove_R2,r.max_remove_d15],
                                           [min(x[0] for x in keep),max(x[1] for i,x in zip(ids,keep) if ((patient==i)&(t<=15)).any())],atol=1e-7)
                diffs=[-diff[j,mask].sum() for mask in [t<=6,(t>6)&(t<=15),t<=15]]
                np.testing.assert_allclose([r.d0,r.d6,r.d15],diffs,atol=1e-7)
                screen=(diff[j].sum()>0 and qs[0,j]>0 and gain[j+mcount].sum()>=0 and gain[j+2*mcount].sum()<=0
                        and max(diffs[:2])<=0 and diffs[2]<0 and r.min_remove_R2>0 and r.max_remove_d15<0
                        and min(result.loc[profile,s,a].R2-result.loc[profile,s,'base'].R2 for s in ['r43','r44'])>0)
                assert r.pass_design==screen
            # 对照 D 的配对差
            stats=np.asarray(all_stats).reshape(5000,3,mcount)
            for label,diffstats in [('X-D',stats[:,:,1]-stats[:,:,0]),('N-D',stats[:,:,2]-stats[:,:,0]),('N-X',stats[:,:,2]-stats[:,:,1])]:
                for j,metric in enumerate(['R2','H','MAPE']):
                    row=extra.loc[profile,design,'all',label,metric]
                    np.testing.assert_allclose([row.low95,row.high95],np.percentile(diffstats[:,j],[2.5,97.5]),atol=1e-9)
            if design=='t':
                for a in ['N']:
                    def err(arm,mask):
                        return np.square(g[arm].to_numpy()[mask]-y[mask]).sum()
                    x=result.loc[profile,design,a]
                    b=result.loc[profile,design,'base']
                    p=result.loc[profile,design,'D']
                    mid=(t>6)&(t<=15)
                    early=err(a,t<=6)<err('base',t<=6) and err(a,t<=6)<=err('D',t<=6)
                    good=err(a,mid)<min(err('base',mid),err('D',mid))
                    overall=x.R2>max(b.R2,p.R2) and x.H>max(b.H,p.H) and x.MAPE<min(b.MAPE,p.MAPE)
                    both=all(gate.loc[profile,d,a].pass_design for d in ['r42','t'])
                    row=gate.loc[profile,'t',a]
                    assert (row.retain_early,row.improve_mid,row.improve_forward)==(early,good,overall)
                    def tail(arm):
                        ratio=g[arm].to_numpy()[t>15]/y[t>15]
                        return ((ratio>.5)&(ratio<2)).sum(), np.mean(abs(1-ratio))
                    hx,mx=tail(a)
                    late=all(hx>tail(c)[0] and mx<tail(c)[1] for c in ['base','D'])
                    assert row.improve_late==late
                    c0=err(a,t<=6)-err('X',t<=6)
                    c6=err(a,mid)-err('X',mid)
                    assert row.parent_ok==bool(max(c0,c6)<=0 and c0+c6<0)
                    assert row.accept==bool(row.parent_ok and profile=="full" and early and good and overall and late and both)
            print(profile,design,"independent check PASS",flush=True)
    pd.DataFrame(diagnostics).to_csv(O/"误差方向.csv",index=False,mode="x")
    pd.DataFrame(envelopes).to_csv(O/'固定预测界.csv',index=False,mode='x')


if __name__=='__main__':
    main()
