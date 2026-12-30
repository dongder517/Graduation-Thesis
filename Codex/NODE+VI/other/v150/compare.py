"""只能读取 v150 已冻结的预测与评价器映射。每个 obs 对齐，无训练依赖。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parents[1]/"code/v150/代码实现150"))
from evaluate import ARMS,PROFILES,SETS,load,sha

SEED=20261226
REPS=5000
KEY=['profile','design','fold','region','weight']
METRICS=['R2','H','MAPE','SSE','SST','MAE','RMSE','bias','logR2','PI95','MDAPE']
MAIN=['r42','t']
EARLY=['0_6','6_15','0_15']


def align(profile,design,lock):
    fs=[load(profile+"_"+arm,design,lock) for arm in ARMS]
    g=fs[0].drop(columns=['p','lo','hi'])
    for arm,f in zip(ARMS,fs):
        pd.testing.assert_frame_equal(g.iloc[:,:len(f.columns)-3],f.drop(columns=['p','lo','hi']),check_exact=True)
        z=f[['obs','p','lo','hi']].rename(columns={'p':arm,'lo':arm+'_lo','hi':arm+'_hi'})
        g=g.merge(z,on="obs",how='left',validate='one_to_one',sort=False)
    assert not g.isna().any().any() and g.obs.is_unique
    assert g.MTX.gt(0).all() and np.isfinite(g.MTX).all()
    return g


def groups(f):
    t=f.TAD
    return {'all':t>=0,'0_6':t<=6,'6_15':(t>6)&(t<=15),'0_15':t<=15,
            '15_21':(t>15)&(t<=21),'21_84':(t>21)&(t<=84),'gt84':t>84,
            '0_1':t<=1,'1_3':(t>1)&(t<=3),'3_6':(t>3)&(t<=6),'gt15':t>15,
            'first':f["first"],'later':~f["first"],'single':~f.multi,'multi':f.multi}


def direct(f,a,w):
    y=f.MTX.to_numpy()
    p=f[a].to_numpy()
    e=p-y
    ratio=p/y
    ape=abs(e)/y
    def mean(x):
        return np.average(x,weights=w)
    ss=w@((y-mean(y))**2)
    sse=w@(e*e)
    ly=np.log(y)
    sslog=w@((ly-mean(ly))**2)
    ix=ape.argsort()
    med=np.median(ape) if np.ptp(w)==0 else ape[ix[np.searchsorted(w[ix].cumsum(),w.sum()/2)]]
    return dict(R2=1-sse/ss if ss>0 and np.ptp(y)>0 else np.nan,H=100*mean((ratio>.5)&(ratio<2)),
                MAPE=100*mean(ape),SSE=sse,SST=ss,MAE=mean(abs(e)),RMSE=mean(e*e)**.5,
                bias=mean(e),MDAPE=100*med,logR2=1-(w@np.log(ratio)**2)/sslog if sslog>0 and np.ptp(y)>0 else np.nan,
                PI95=100*mean((f[a+"_lo"]<=y)&(y<=f[a+"_hi"])),PI_width=mean(f[a+"_hi"]-f[a+"_lo"]),
                misses=int(np.sum((ratio<=.5)|(ratio>=2))))


def blocks(f):
    # 每人一行，可直接用整簇重复数左乘。前五列是共同分母。
    _,ix=np.unique(f.patient.to_numpy(),return_inverse=True)
    y=f.MTX.to_numpy()
    ly=np.log(y)
    ys=[np.ones(len(f)),y,y*y,ly,ly*ly]
    ordered=[]
    for a in ARMS:
        p=f[a].to_numpy()
        e=p-y
        r=p/y
        ape=abs(e)/y
        ys.extend([e*e,(r>.5)&(r<2),ape,abs(e),e,np.log(r)**2,
                   (f[a+"_lo"].to_numpy()<=y)&(y<=f[a+"_hi"].to_numpy())])
        order=ape.argsort()
        ordered.append((100*ape[order],ix[order]))
    return np.array([np.bincount(ix,weights=x) for x in ys]).T,ordered


def delta(b):
    n,sy,sy2,sl,sl2=b[:,:5].T
    ss=sy2-sy*sy/n
    sst_log=sl2-sl*sl/n
    se,h,m,ae,e,le,hit=b[:,5:12].T
    out=[]
    def div(a,d,s):
        good=(n>=2)&(d>64*np.finfo(float).eps*s)
        return np.divide(a,d,out=np.full_like(n,np.nan),where=good)
    for start in range(12,b.shape[1],7):
        q,k,c,d,u,v,z=b[:,start:start+7].T
        out.append(np.column_stack([div(se-q,ss,sy2),100*(k-h)/n,100*(c-m)/n,q-se,
                                    n*0,(d-ae)/n,np.sqrt(q/n)-np.sqrt(se/n),(u-e)/n,
                                    div(le-v,sst_log,sl2),100*(z-hit)/n]))
    return np.stack(out,axis=1)


def paired(f,meta,est,ci,loo,contrasts):
    block,order=blocks(f)
    n=len(block)
    total=block.sum(0)
    point=delta(total[None])[0]
    omitted=delta(total[None]-block)
    rng=np.random.default_rng(SEED)
    samples=[]
    for start in range(0,REPS,96):
        b=min(96,REPS-start)
        ids=rng.integers(n,size=(b,n))+np.arange(b)[:,None]*n
        count=np.bincount(ids.ravel(),minlength=b*n).reshape(b,n)
        stats=delta(count@block)
        med=[]
        for sorted_ape,ix in order:
            cumul=np.cumsum(count[:,ix],axis=1,dtype=np.int32)
            size=cumul[:,-1:]
            i=(cumul<((size+1)//2)).sum(1)
            j=(cumul<((size+2)//2)).sum(1)
            med.append((sorted_ape[i]+sorted_ape[j])*.5)
        dif=np.column_stack([v-med[0] for v in med[1:]])
        samples.append(np.concatenate([stats,dif[:,:,None]],axis=2))
    samples=np.concatenate(samples)
    # 同一整簇抽样内先相减再取分位点，不能相减两个边际区间。
    assert ARMS==['base','D','X','N']
    for label,weights in [('X-D',[-1,1,0]),('N-D',[-1,0,1]),('N-X',[0,-1,1])]:
        w=np.asarray(weights)
        for metric in ['R2','H','MAPE','SSE']:
            j=METRICS.index(metric)
            value=point[:,j]@w
            boot=samples[:,:,j]@w
            boot=boot[np.isfinite(boot)]
            assert len(boot)==REPS
            lo,hi=np.quantile(boot,[.025,.975])
            drop=omitted[:,:,j]@w
            direct=sum(k*(est[a][metric]-est["base"][metric]) for k,a in zip(w,ARMS[1:]))
            np.testing.assert_allclose(value,direct,rtol=1e-8,atol=1e-7)
            contrasts.append(dict(**meta,contrast=label,metric=metric,delta=value,
                                  low95=lo,high95=hi,valid=len(boot),
                                  min_remove=np.nanmin(drop),max_remove=np.nanmax(drop)))
    for i,arm in enumerate(ARMS[1:]):
        for j,key in enumerate(METRICS):
            obs=est[arm][key]-est["base"][key]
            if j<len(METRICS)-1:
                np.testing.assert_allclose(obs,point[i,j],rtol=1e-7,atol=1e-7,equal_nan=True)
                v=omitted[:,i,j]
                v=v[np.isfinite(v)]
                loo.append(dict(**meta,arm=arm,metric=key,delta=obs,patients=n,valid=len(v),
                                minimum=min(v,default=np.nan),maximum=max(v,default=np.nan),
                                reverse=int(np.sum(v*obs<0))))
            v=samples[:,i,j]
            v=v[np.isfinite(v)]
            a,b,c,d=np.quantile(v,[.0125,.025,.975,.9875]) if len(v) else (np.nan,)*4
            ci.append(dict(**meta,arm=arm,metric=key,patients=n,n=len(f),delta=obs,
                           low95=b,high95=c,low975=a,high975=d,valid=len(v),reps=REPS))


def influence(f,meta,stats,people):
    b,_=blocks(f)
    for i,arm in enumerate(ARMS):
        start=5+i*7
        se=b[:,start]
        miss=b[:,0]-b[:,start+1]
        ape=b[:,start+2]
        def share(x,k):
            return 100*np.sort(x)[-k:].sum()/x.sum() if x.sum()>0 else np.nan
        out=dict(**meta,arm=arm,patients=len(b),sse=se.sum(),misses=int(miss.sum()),sumAPE=ape.sum()*100)
        for name,x in [('SSE',se),('miss',miss),('APE',ape)]:
            out[name+'_top1_pct']=share(x,1)
            out[name+'_top5_pct']=share(x,5)
        if i:
            diff=se-b[:,5]
            out.update(SSE_better=int(sum(diff<0)),SSE_worse=int(sum(diff>0)),SSE_equal=int(sum(diff==0)),
                       hit_better=int(sum(b[:,start+1]>b[:,6])),APE_better=int(sum(ape<b[:,7])))
            # 保留所有人的真值方差，仅移除对变化贡献最大的一个或五个人的差值。
            out['deltaSSE']=diff.sum()
            for k in [1,5]:
                top=abs(diff).argsort()[-k:]
                out['abs_delta_top'+str(k)+'_pct']=share(abs(diff),k)
                out['delta_others'+str(k)]=diff.sum()-diff[top].sum()
                out['miss_top'+str(k)+'_by_SSE']=int(miss[se.argsort()[-k:]].sum())
                out['ape_top'+str(k)+'_by_SSE_pct']=100*ape[se.argsort()[-k:]].sum()/ape.sum()
        np.testing.assert_allclose(se.sum(),stats[arm]["SSE"])
        people.append(out)


def report(f,profile,design,tables,detailed=True):
    rows,ci,loo,people,contrib,contrasts=tables
    frames=[("pooled",f)]
    if detailed:
        frames.extend(f.groupby("fold",sort=False))
    for fold,part in frames:
        stats={}
        for region,mask in groups(part).items():
            g=part[mask]
            patients=g.patient.nunique()
            for weight in ('obs','patient'):
                meta=dict(profile=profile,design=design,fold=fold,region=region,weight=weight)
                summ={}
                for a in ARMS:
                    val={}
                    if patients>=5:
                        w=np.ones(len(g)) if weight=='obs' else 1/g.groupby("patient").patient.transform('size').to_numpy()
                        val=direct(g,a,w)
                    summ[a]=val
                    rows.append(dict(**meta,arm=a,patients=patients,courses=g.group_id.nunique(),n=len(g),**val))
                if weight=='obs' and fold=='pooled' and patients>=5:
                    stats[region]=summ
                    if detailed:
                        influence(g,meta,summ,people)
                    if design in MAIN and region in ['all',*EARLY,'gt15']:
                        paired(g,meta,summ,ci,loo,contrasts)
        if fold=='pooled':
            for a in ARMS[1:]:
                ss=stats['all']['base']['SST']
                ds={k:(stats[k]['base']['SSE']-stats[k][a]['SSE'])/ss for k in ('0_6','6_15','gt15')}
                dr=stats['all'][a]['R2']-stats['all']['base']['R2']
                np.testing.assert_allclose(sum(ds.values()),dr,atol=1e-12)
                contrib.append(dict(profile=profile,design=design,arm=a,delta_R2=dr,SST=ss,**ds))


def assess(profile,lock):
    tables=[[] for i in range(6)]
    common=[]
    fwd=align(profile,'t',lock)
    report(fwd,profile,'t',tables)
    for design in SETS[:3]:
        g=align(profile,design,lock)
        report(g,profile,design,tables)
        obs=g.obs.isin(fwd.obs)
        same,rest=g[obs],g[~obs]
        keys=['patient','group_id','MTX','TAD','year']
        pd.testing.assert_frame_equal(same.set_index('obs')[keys].sort_index(),
                                      fwd.set_index('obs')[keys].sort_index(),check_exact=True)
        assert (len(same),len(rest))==(3044,2434)
        for suffix,part in [('same',same),('rest',rest)]:
            report(part,profile,design+'_'+suffix,tables,False)
        def ss(part,a):
            return np.square(part.MTX-part[a]).sum()
        for a in ARMS[1:]:
            denom=np.square(g.MTX-g.MTX.mean()).sum()
            rec=dict(profile=profile,design=design,arm=a,patient_overlap=len(set(same.patient)&set(rest.patient)),
                     course_overlap=len(set(same.group_id)&set(rest.group_id)))
            for key,h in [('same',same),('rest',rest),('forward',fwd)]:
                sst=np.square(h.MTX-h.MTX.mean()).sum()
                diff=ss(h,a)-ss(h,'base')
                rec.update({key+'_n':len(h),key+'_SST':sst,key+'_dSSE':diff,key+'_dR2':-diff/sst})
                if key!='forward':
                    rec[key+'_contribution']=-diff/denom
            rec['all_dR2']=(ss(g,'base')-ss(g,a))/denom
            np.testing.assert_allclose(rec['same_contribution']+rec['rest_contribution'],rec['all_dR2'],atol=1e-12)
            common.append(rec)
    return [*tables,common]


def decision(x,ci,loo,audit):
    for frame in (x,ci,loo):
        assert frame.index.is_unique
    for p in PROFILES:
        for d in SETS:
            for region in ['all','0_6','6_15','0_15','gt15']:
                for a in ARMS:
                    key=(p,d,'pooled',region,'obs',a)
                    z=x.loc[key]
                    assert np.isfinite(z[['R2','H','MAPE','SSE','SST']].to_numpy(float)).all()
                    assert z.SST>0 and z.SSE>=0 and z.patients>=5 and 0<=z.H<=100 and z.MAPE>=0
                    if d in MAIN and a!='base':
                        for m in ['R2','H','MAPE','SSE']:
                            c=ci.loc[key+(m,)]
                            r=loo.loc[key+(m,)]
                            assert c.valid==REPS==c.reps and r.valid==z.patients==r.patients
                            assert np.isfinite([c.low975,c.high975,c.low95,c.high95,r.minimum,r.maximum]).all()
    rows=[]
    for c in PROFILES:
        for arm in ARMS[1:]:
            def diff(s,m,h='all'):
                a=x.loc[(c,s,'pooled',h,'obs',arm),m]
                return a-x.loc[(c,s,'pooled',h,'obs','base'),m]
            stable=[diff(s,'R2') for s in ('r43','r44')]
            sub=[]
            for s in MAIN:
                def idx(g,k):
                    return (c,s,'pooled',g,'obs',arm,k)
                q=ci.loc[idx('all','R2')]
                r=loo.loc[idx('all','R2')]
                h=loo.loc[idx('0_15','SSE')]
                v=dict(profile=c,design=s,arm=arm,dR2=diff(s,'R2'),lower975=q.low975,
                       dH=diff(s,'H'),dMAPE=diff(s,'MAPE'),d0=diff(s,'SSE','0_6'),
                       d6=diff(s,'SSE','6_15'),d15=diff(s,'SSE','0_15'),min_remove_R2=r.minimum,
                       max_remove_d15=h.maximum,r43=stable[0],r44=stable[1],audit=audit)
                v["pass_design"]=bool(audit and v['dR2']>0 and q.low975>0 and v['dH']>=0 and v['dMAPE']<=0
                    and v['d0']<=0 and v['d6']<=0 and v['d15']<0 and r.minimum>0 and h.maximum<0
                    and r.valid==r.patients and h.valid==h.patients and min(stable)>0)
                sub.append(v)
            # 向前目标加严。旧对照单列，不纳入新候选的选择。
            def versus_d(metric,region='all'):
                return x.loc[(c,'t','pooled',region,'obs',arm),metric]-x.loc[(c,'t','pooled',region,'obs','D'),metric]
            v=next(t for t in sub if t['design']=='t')
            new=arm=='N'
            def vx(reg):
                return x.loc[(c,'t','pooled',reg,'obs',arm),'SSE']-x.loc[(c,'t','pooled',reg,'obs','X'),'SSE']
            d0,d6=vx('0_6'),vx('6_15')
            keep=(d0<=0 and d6<=0 and d0+d6<0)
            early=versus_d('SSE','0_6')<=0 and v['d0']<0
            mid=max(versus_d('SSE','6_15'),v['d6'])<0
            overall=(min(versus_d('R2'),v['dR2'])>0 and min(versus_d('H'),v['dH'])>0
                     and max(versus_d('MAPE'),v['dMAPE'])<0)
            late=min(versus_d('H','gt15'),diff('t','H','gt15'))>0 and max(versus_d('MAPE','gt15'),diff('t','MAPE','gt15'))<0
            for v in sub:
                v['pass_profile']=all(t['pass_design'] for t in sub)
                v.update(parent0=d0,parent6=d6,parent_ok=bool(keep),candidate=new,retain_early=bool(early),improve_mid=bool(mid),
                         improve_forward=bool(overall),improve_late=bool(late),accept=bool(c=="full" and new and keep and v['pass_profile'] and early and mid and overall and late))
                rows.append(v)
    return pd.DataFrame(rows)


def run():
    assert __debug__ and sha(O/"预测冻结.csv")==sys.argv[1]
    lock=pd.read_csv(O/"预测冻结.csv",index_col="tag")
    assert lock.index.is_unique and len(lock)==19*len(ARMS)*len(PROFILES)
    logs=pd.read_csv(O/"访问记录.csv")
    diag=pd.read_csv(O/"盲诊断.csv")
    wanted={(k,z) for k in lock.index if "_N_" in k for z in ("fit","infer")}
    audit=(len(logs)==len(wanted)==logs.pid.nunique() and logs.verified.all() and
           set(zip(logs.task,logs.kind))==wanted and len(diag)==diag.task.nunique()==144 and
           set(diag.task)=={k for k in lock.index if not k.endswith("_control")})
    assert audit
    result=[assess(p,lock) for p in PROFILES]
    frames=[pd.DataFrame(result[0][j]+result[1][j]) for j in range(7)]
    key=KEY+['arm']
    screen=decision(frames[0].set_index(key),frames[1].set_index(key+['metric']),
                    frames[2].set_index(key+['metric']),audit)
    names=['分层指标','配对区间','逐人移除','患者贡献','分窗贡献','相对D','同观测对照','判定']
    for name,f in zip(names,frames+[screen]):
        f.to_csv(O/(name+'.csv'),index=False,mode='x',na_rep="NA",float_format="%.14g")
    print(screen[['profile','design','arm','dR2','dH','dMAPE','pass_profile','accept']].to_string(index=False))


if __name__=='__main__':
    run()
