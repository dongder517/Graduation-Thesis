"""独立评价，只从冻结预测和评价器保管的映射进行配对。不导入模型或训练模块。"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
V=O.parents[1]/"code/v119/代码实现119"
sys.path.insert(0,str(V))
from evaluate import SETS,PROFILES,ARMS,calculate_clinical_metrics,load,sha

B=5000
SEED=20261226
METRICS=["R2","H","MAPE","SSE","SST","RMSE","bias","median_ratio"]
KEYS=["condition","scheme","fold","stratum","weight"]


def groups(f,condition):
    t=f.TAD
    yield "all",np.ones(len(f),dtype=bool)
    yield "0_6",t<=6
    for a,b in [(6,15),(15,21),(21,84)]:
        yield f"{a}_{b}",(t>a)&(t<=b)
    yield "gt84",t>84
    yield "le1",t<=1
    yield "zero",t==0
    yield "single",~f.multi
    yield "multiple",f.multi
    yield "first",f["first"]
    yield "subsequent",~f["first"]
    yield "before2019",f.year<2019
    for year in (2019,2021,2023):
        yield str(year)+"_"+str(year+1),f.year.between(year,year+1)
    if condition=="full":
        for q in range(1,5):
            yield "CLCR_Q"+str(q),f.renal==q


def score(f,which,weight):
    ids=f.patient.to_numpy()
    record=dict(patients=f.patient.nunique(),courses=f.group_id.nunique(),n=len(f))
    if not len(f):
        return record
    w=None
    if weight=="patient":
        _,ix,count=np.unique(ids,return_inverse=True,return_counts=True)
        w=1./count[ix]
    y=f.MTX.to_numpy()
    p=f[which].to_numpy()
    vals=calculate_clinical_metrics(y,p,w)
    record.update(vals)
    record["miss"]=int(np.sum((p/y<=.5)|(p/y>=2)))
    if len(f)==1:
        # 只存误差量，避免用两个汇总数反推单例浓度。
        record["median_ratio"]=record["MAPE"]=np.nan
    return record


def align(condition,scheme,lock):
    stem="r42" if scheme=="matched" else scheme
    base=load(condition+"_base",stem,lock).rename(columns={"p":"base"})
    for arm in ARMS[1:]:
        other=load(condition+"_"+arm,stem,lock)
        keys=other.drop(columns="p")
        pd.testing.assert_frame_equal(base[keys.columns],keys,check_exact=True)
        base=base.merge(other[["obs","p"]].rename(columns={"p":arm}),on="obs",
                        how="left",sort=False,validate="one_to_one")
    if scheme=="matched":
        forward=load(condition+"_base","t",lock)
        base=base.loc[base.obs.isin(forward.obs)].reset_index(drop=True)
        assert len(base)==3044
        cols=["MTX","patient","TAD","group_id","year"]
        pd.testing.assert_frame_equal(base.set_index("obs")[cols].sort_index(),
                                      forward.set_index("obs")[cols].sort_index(),check_exact=True)
    assert base.obs.is_unique and np.isfinite(base[ARMS]).all().all() and (base[ARMS]>0).all().all()
    return base


def sufficient(y,ps,ix,unit):
    # 每一行是一个患者。重复抽中者按整行重复。
    def total(x):
        return np.bincount(ix,weights=unit*x)
    terms=[total(np.ones_like(y)),total(y),total(y*y)]
    for p in ps:
        e=p-y
        terms.extend([total(e*e),total((p/y>.5)&(p/y<2)),total(abs(e)/y),total(e)])
    return np.stack(terms,axis=1)


def paired(sums):
    n,sy,sy2=sums[:,:3].T
    ss=sy2-sy*sy/n
    # 浮点消去时拒绝将常数响应伪装成有变异。
    valid=ss>64*np.finfo(float).eps*np.maximum(sy2,sy*sy/n)
    sq,h,ape,bias=sums[:,3:7].T
    rows=[]
    for j in range(7,sums.shape[1],4):
        q,m,a,d=sums[:,j:j+4].T
        delta=np.divide(sq-q,ss,out=np.full(len(n),np.nan),where=valid)
        rows.append(np.column_stack([delta,100*(m-h)/n,100*(a-ape)/n,q-sq,
                                     np.zeros(len(n)),np.sqrt(q/n)-np.sqrt(sq/n),(d-bias)/n]))
    return np.stack(rows,1)


def cluster_counts(draws,n):
    code=draws+n*np.arange(len(draws))[:,None]
    return np.bincount(code.ravel(),minlength=n*len(draws)).reshape(-1,n)


def median_replicates(counts,orders,ix,unit,equal):
    # 保留整簇抽样中同一人的所有重复采血，按排序后的加权秩计算中位数。
    med=[]
    for ratio,ordered in orders:
        a=counts[:,ix[ordered]]
        if equal:
            cum=np.cumsum(a*unit[ordered],axis=1)
            half=counts.sum(1)[:,None]*.5
            k=(cum<half-1e-10).sum(1)
            med.append(ratio[k])
        else:
            cum=np.cumsum(a,axis=1,dtype=np.int32)
            size=cum[:, -1:]
            l=(cum<((size+1)//2)).sum(1)
            r=(cum<((size+2)//2)).sum(1)
            med.append(.5*(ratio[l]+ratio[r]))
    return np.stack([m-med[0] for m in med[1:]],axis=1)


def paired_audit(g,region,stats):
    _,ix,cnt=np.unique(g.patient.to_numpy(),return_inverse=True,return_counts=True)
    n=len(cnt)
    y=g.MTX.to_numpy()
    ps=g[ARMS].to_numpy().T
    equal=region["weight"]=="patient"
    unit=1./cnt[ix] if equal else np.ones(len(ix))
    block=sufficient(y,ps,ix,unit)
    total=block.sum(0)
    point=paired(total[None])[0]
    for i,arm in enumerate(ARMS[1:]):
        expected=np.array([stats[arm][k]-stats["base"][k] for k in METRICS[:-1]])
        np.testing.assert_allclose(point[i],expected,rtol=1e-7,atol=1e-7,equal_nan=True)
    # 每个范围按患者升序使用同一种子和相同抽样索引，同时计算候选与基线之差。
    rng=np.random.default_rng(SEED)
    orders=[(np.sort(p/y),np.argsort(p/y)) for p in ps]
    draws=[]
    for start in range(0,B,128):
        count=cluster_counts(rng.integers(n,size=(min(128,B-start),n)),n)
        metrics=paired(count@block)
        delta_med=median_replicates(count,orders,ix,unit,equal)
        draws.append(np.concatenate([metrics,delta_med[:,:,None]],axis=2))
    draws=np.concatenate(draws)
    omit=paired(total[None]-block) if n>1 else np.empty((0,len(ARMS)-1,7))
    ci=[]
    influence=[]
    for i,arm in enumerate(ARMS[1:]):
        for j,k in enumerate(METRICS):
            pt=stats[arm][k]-stats["base"][k]
            vals=draws[:,i,j]
            vals=vals[np.isfinite(vals)]
            if not np.isfinite(pt) or not len(vals):
                lo=hi=np.nan
                vals=[]
            else:
                lo,hi=np.quantile(vals,[.025,.975])
            ci.append(dict(**region,contrast=arm+"-base",metric=k,patients=n,n=len(y),delta=pt,
                           lower=lo,upper=hi,valid=len(vals),reps=B))
            if j>=7:
                continue
            v=omit[:,i,j]
            v=v[np.isfinite(v)]
            influence.append(dict(**region,contrast=arm+"-base",metric=k,delta=pt,patients=n,valid=len(v),
                                  minimum=v.min() if len(v) else np.nan,maximum=v.max() if len(v) else np.nan,
                                  max_abs_change=abs(v-pt).max() if len(v) else np.nan,
                                  sign_flip=int((v*pt<0).sum()),nonpositive=int((v<=0).sum())))
    return ci,influence


def study(job):
    condition,scheme=job
    lock=pd.read_csv(O/"预测冻结.csv",index_col="tag")
    f=align(condition,scheme,lock)
    rows,interval,influence=[],[],[]
    frames=[("pooled",f)]
    if scheme!="matched":
        frames.extend(list(f.groupby("fold",sort=False)))
    for fold,sub in frames:
        for name,mask in groups(sub,condition):
            g=sub[mask]
            for weight in ("obs","patient"):
                region=dict(condition=condition,scheme=scheme,fold=fold,stratum=name,weight=weight)
                s={arm:score(g,arm,weight) for arm in ARMS}
                for arm,value in s.items():
                    rows.append(dict(**region,arm=arm,**value))
                if fold=="pooled" and g.patient.nunique()>=2 and (weight=="obs" or name=="all"):
                    a,b=paired_audit(g,region,s)
                    interval.extend(a)
                    influence.extend(b)
    return rows,interval,influence


def decision(df,ci,impact):
    out=[]
    for c in PROFILES:
        def item(s,a,group="all"):
            return df.loc[(c,s,"pooled",group,"obs",a)]
        changes=[]
        checks=[]
        flips=[]
        uncertain=[]
        for s in ("r42","t"):
            a,b=item(s,"new"),item(s,"base")
            d=a.R2-b.R2
            changes.append(d)
            checks.append(d>0 and a.H>=b.H and a.MAPE<=b.MAPE and item(s,"new","6_15").SSE<=item(s,"base","6_15").SSE)
            key=(c,s,"pooled","all","obs","new-base","R2")
            flips.append(int(impact.loc[key].sign_flip))
            x=ci.loc[key]
            uncertain.append(bool(x.lower<=0<=x.upper))
        stable=[item(s,"new").R2-item(s,"base").R2 for s in ("r43","r44")]
        out.append(dict(condition=c,delta42=changes[0],delta_forward=changes[1],delta43=stable[0],delta44=stable[1],
                        positive_both=all(x>0 for x in changes),CI42_zero=uncertain[0],CIt_zero=uncertain[1],
                        reverse_seed=any(x*changes[0]<0 for x in stable),flips42=flips[0],flips_t=flips[1],
                        screen=all(checks)))
    return pd.DataFrame(out)


def run():
    if not __debug__:
        raise RuntimeError("启用断言")
    assert sha(O/"预测冻结.csv")==sys.argv[1]
    assert len(pd.read_csv(O/"访问记录.csv"))==152
    jobs=[(c,s) for c in PROFILES for s in SETS+["matched"]]
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(study,jobs))
    reports=[pd.DataFrame([row for rr in results for row in rr[k]]) for k in range(3)]
    full,ci,loo=reports
    by=KEYS+["contrast","metric"]
    screen=decision(full.set_index(KEYS+["arm"]),ci.set_index(by),loo.set_index(by))
    for name,d in zip(["分层指标","配对区间","逐人移除","筛选"],reports+[screen]):
        d.to_csv(O/(name+".csv"),index=False,mode="x",na_rep="NA",float_format="%.12g")
    print(screen.to_string(index=False))


if __name__=="__main__":
    run()
