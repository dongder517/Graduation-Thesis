"""v153，只读开发集冻结文件，向标准输出写汇总，无拟合、校准或单行结果。
从 Codex/NODE+VI 运行 python -B other/v152/guard.py other/v153/复验.py
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

assert __debug__
ROOT=Path(__file__).resolve().parents[2]
O=ROOT/'other'
V=range(143,153)
A=['base','D','X']
ALL=A+[str(i) for i in V]
SEED=20261226

def check(path,key):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==key,path

def compare(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-8)

def digest_ids(s):
    return hashlib.sha256(s.to_numpy('<i8').tobytes()).hexdigest()

def metric(y,p):
    e=p-y
    q=p/y
    ss=np.square(y-y.mean()).sum()
    se=e@e
    return dict(R2=1-se/ss,H=((q>.5)&(q<2)).mean()*100,MAPE=100*abs(q-1).mean(),
                SSE=se,SST=ss,RMSE=np.sqrt(se/len(e)),MDAPE=100*np.median(abs(q-1)))

def by_obs(df):
    t=df.TAD
    return {'all':t>=0,'0_6':t<=6,'6_15':(t>6)&(t<=15),'gt15':t>15}

def render(key,rows):
    print('\n##',key)
    print(pd.DataFrame(rows).to_csv(index=False,float_format='%.8f'),end='')

def timing(index):
    # 在停滴为零的坐标系计算各输注段的并集。保留间隙、重叠和跨年疗程。
    u=index.drop_duplicates('group_id')
    stats={'gap_courses':0,'overlap_courses':0}
    for x in u.itertuples():
        spans=[]
        for j in range(3):
            a,d,l=(getattr(x,k+'_'+str(j)) for k in ('AMT','duration','lag'))
            assert min(a,d,l)>=0 and ((a>0)==(d>0))
            if a>0:
                spans.append((-l-d,-l))
        spans.sort()
        assert spans and max(e for _,e in spans)==0
        changes=[s-max(t[1] for t in spans[:j]) for j,(s,e) in enumerate(spans) if j]
        stats['gap_courses']+=int(any(c>1.e-9 for c in changes))
        stats['overlap_courses']+=int(any(c< -1.e-9 for c in changes))
    stats['course_across_years']=int(index.groupby('group_id').year.nunique().gt(1).sum())
    g=index.groupby('patient')
    assert g.first_year.nunique().eq(1).all()
    diff=g.year.min()-g.first_year.first()
    assert diff.ge(0).all()
    stats['first_year_earlier']=int(diff.gt(0).sum())
    stats['max_year_diff']=int(diff.max())
    ref=json.loads((O/'v152'/'准备核验.json').read_text())
    assert all(ref[k]==v for k,v in stats.items())
    render("timing",[stats])

def audit():
    frames={}
    count=0
    rows=[]
    for i in V:
        o=O/f'v{i}'
        v=ROOT/f'code/v{i}/代码实现{i}'
        d=v/'data'
        for manifest in [o/'锁定.sha256',o/'runtime/frozen.sha256',o/'runtime/checked.sha256']:
            for line in manifest.read_text().splitlines():
                h,p=line.split('  ',1)
                check(ROOT/p,h)
        check(d/'tran_nn.csv','2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020')
        check(o/'分折.csv','311dd5861da1473aaad0f39d7f042dcbb54bf99a4b8f633ae8162650dcf0d177')
        index=pd.read_csv(d/'tran_nn.csv',float_precision='round_trip')
        assert index.obs.is_unique and index.patient.nunique()==675
        assert index.group_id.nunique()==3049 and index.groupby('group_id').patient.nunique().eq(1).all()
        assert index.TAD.ge(0).all() and index.groupby('group_id').TAD.diff().dropna().gt(0).all()
        excluded=set(json.loads((v/'config.json').read_text())['data']['test_ranks'])
        assert len(excluded)==76 and excluded.isdisjoint(index.patient)
        idx=index.set_index(['group_id','TAD'],drop=False)
        assert index.MTX.gt(0).all() and np.isfinite(index.to_numpy()).all()
        if i==143:
            timing(index)
        assert idx.index.is_unique
        fs=pd.read_csv(o/'分折.csv',index_col='fold')
        tab=pd.read_csv(o/'预测冻结.csv',index_col='tag')
        ref=pd.read_csv(o/'分层指标.csv').query("weight=='obs' and fold=='pooled'").set_index(['profile','design','region','arm'])
        assert tab.index.is_unique and len(tab)==152 and len(fs)==18
        gate=pd.read_csv(o/'判定.csv')
        assert len(gate)==12 and not gate.accept.any()
        negatives=pd.read_csv(o/'负控.csv')
        assert len(negatives)>0 and negatives.unchanged.all()
        for key,r in tab.iterrows():
            check(v/'model'/(key+'.pt'),r.weights)
            check(d/'pred'/(key+'.npy'),r.prediction)
            if key.endswith('_control'):
                for field in ('initial','scaler','state','prediction'):
                    assert r[field]==tab.loc[key[:-8],field]
        for prof in ['full','reduced']:
            for mode in ['t','r42','r43','r44']:
                parts=[]
                for k,r in fs[fs.index.str.startswith(mode)].iterrows():
                    fp,qp,hp=d/prof/(k+'.fit.csv'),d/prof/(k+'.query.csv'),d/'private'/(k+'.csv')
                    for path,key in [(fp,prof+'_fit'),(qp,prof+'_query'),(hp,'held')]:
                        check(path,r[key])
                    f=pd.read_csv(hp,float_precision='round_trip')
                    fit=pd.read_csv(fp,float_precision='round_trip')
                    q=pd.read_csv(qp,float_precision='round_trip')
                    want={'group_id','TAD','Age','BSA2','BW','Gender','H'}|{f'{x}_{n}' for x in ('AMT','duration','lag') for n in range(3)}
                    if prof=='full':want|={'CLCR','ALB','Cr','BUN','eGFR1','HCT'}
                    assert set(q)==want
                    assert q.groupby('group_id')[sorted(want-{'group_id','TAD'})].nunique().eq(1).all().all()
                    assert np.array_equal(q[['group_id','TAD']],f[['group_id','TAD']])
                    tr=idx.loc[pd.MultiIndex.from_frame(fit[['group_id','TAD']])]
                    va=idx.loc[pd.MultiIndex.from_frame(q[['group_id','TAD']])]
                    assert np.array_equal(va[['obs','patient','year']],f[['obs','patient','year']])
                    assert set(fit)==want|{'patient','MTX'}
                    assert np.array_equal(fit.to_numpy(),tr[fit.columns].to_numpy())
                    assert np.array_equal(q.to_numpy(),va[q.columns].to_numpy())
                    assert np.array_equal(f.MTX,va.MTX)
                    if k=='r42_0' and prof=='full':
                        pc=d/'private/permuted.csv'
                        check(pc,r.control)
                        ctrl=pd.read_csv(pc,float_precision='round_trip')
                        assert np.array_equal(ctrl.obs,f.obs)
                        assert np.array_equal(np.sort(ctrl.MTX),np.sort(f.MTX))
                        assert not np.array_equal(ctrl.MTX,f.MTX)
                    assert set(tr.patient).isdisjoint(va.patient) and set(tr.obs).isdisjoint(va.obs)
                    assert set(fit.group_id).isdisjoint(q.group_id)
                    assert digest_ids(tr.obs)==r.fit_obs and digest_ids(va.obs)==r.query_obs
                    if mode=='t':
                        year=int(k[1:])
                        assert tr.year.max()<year
                        assert va.year.between(year,year+1).all() and va.first_year.between(year,year+1).all()
                    f['fold']=k
                    for a in A+['N']:
                        tag=f'{prof}_{a}_{k}'
                        assert tab.loc[tag,'obs']==r.query_obs
                        z=np.load(d/'pred'/(tag+'.npy'),allow_pickle=False)
                        assert np.isfinite(z).all() and (z>0).all() and z.shape==(len(f),3)
                        f[a]=z[:,0]
                        f[a+'cov']=(z[:,1]<=f.MTX)&(f.MTX<=z[:,2])
                    parts.append(f)
                f=pd.concat(parts,ignore_index=True)
                assert f.obs.is_unique and f.MTX.gt(0).all()
                for w,mask in by_obs(f).items():
                    g=f.loc[mask]
                    for a in A+['N']:
                        vals=metric(g.MTX.values,g[a].values)
                        vals['PI95']=100*g[a+'cov'].mean()
                        old=ref.loc[(prof,mode,w,a)]
                        compare(list(vals.values()),old[list(vals)].values.astype(float))
                        count+=1
                if prof=='full':
                    b=f.drop(columns=['N','Ncov'])
                    if mode not in frames:frames[mode]=b.copy()
                    pd.testing.assert_frame_equal(frames[mode][b.columns],b,check_exact=True)
                    frames[mode][str(i)]=f.N
                    frames[mode][str(i)+'cov']=f.Ncov
        rows.append(dict(version=i,fit_queries=36,frozen=len(tab),metric_blocks=count-128*(i-143),promoted=False))
    assert count==1280
    render("audit",rows)
    assert len(frames['t'])==3044 and len(frames['r42'])==5478
    f=frames['t']
    r=frames['r42'].set_index('obs').loc[f.obs].reset_index()
    assert np.array_equal(r[['MTX','patient','TAD','group_id']],f[['MTX','patient','TAD','group_id']])
    frames['matched']=r
    return frames

def band(y,p):
    # 距离下界，不构造用真值选出的预测向量。
    lo=p.min(1)
    hi=p.max(1)
    d=np.maximum(0,np.maximum(lo-y,y-hi))
    loss=d*d
    n=len(y)
    return dict(n=n,best_R2=1-loss.sum()/((y-y.mean())**2).sum(),
                best_H=100*((hi>.5*y)&(lo<2*y)).mean(),best_MAPE=100*(d/y).mean(),
                SSE=loss.sum(),above=(lo>y).sum(),below=(hi<y).sum(),
                all_low=(hi<=.5*y).sum(),all_high=(lo>=2*y).sum(),
                SSE_over=loss[lo>y].sum(),SSE_under=loss[hi<y].sum())

def paired(f,c,b):
    y=f.MTX.to_numpy()
    ix=np.unique(f.patient,return_inverse=True)[1]
    n=ix.max()+1
    def obs(k):
        r=f[k].to_numpy()/y
        return [(f[k].to_numpy()-y)**2,((r>.5)&(r<2)).astype(float)*100,abs(r-1)*100]
    arr=[np.ones_like(y),y,y*y]+[u-v for u,v in zip(obs(c),obs(b))]
    m=np.stack([np.bincount(ix,weights=val) for val in arr],1)
    def diff(s):
        size,sy,sy2,de,dh,da=s.T
        sst=sy2-sy**2/size
        assert (sst>0).all()
        return np.column_stack([-de/sst,dh/size,da/size])
    rng=np.random.default_rng(SEED)
    blocks=[]
    for _ in range(50):
        ids=rng.integers(n,size=(100,n))
        blocks.append(diff(m[ids].sum(1)))
    draws=np.vstack(blocks)
    rem=diff(m.sum(0)-m)
    val=diff(m.sum(0,keepdims=True))[0]
    return [dict(pair=c+'-'+b,metric=name,diff=val[j],low=np.quantile(draws[:,j],.025),
                 high=np.quantile(draws[:,j],.975),lower975=np.quantile(draws[:,j],.0125),
                 omitmin=rem[:,j].min(),omitmax=rem[:,j].max())
            for j,name in enumerate(['R2','H','MAPE'])]


def shape_checks(frames):
    # p 为单调下降约束下的最小平方投影，仅返还合计下界。
    def distance(y):
        blocks=[]
        for u in y:
            blocks.append((u,1))
            while len(blocks)>1 and blocks[-2][0]<blocks[-1][0]:
                b,m=blocks.pop()
                a,n=blocks.pop()
                blocks.append(((a*n+b*m)/(n+m),n+m))
        p=np.repeat(*zip(*blocks))
        # 下降序列约束的 KKT 条件，乘子是累计 p-y。
        dual=(p-y).cumsum()
        assert (np.diff(p)<=0).all() and abs(dual[-1])<1e-8 and dual.min()>-1e-8
        compare(np.diff(p)*dual[:-1],0)
        return np.square(p-y).sum()
    row=[]
    rate=[]
    for name in ['r42','t']:
        f=frames[name].sort_values(['group_id','TAD'])
        inc=f.groupby('group_id').MTX.diff()>0
        y=f.MTX.to_numpy()
        loss=sum(distance(g.MTX.to_numpy()) for _,g in f.groupby('group_id') if len(g)>1)
        violations=(f.groupby('group_id')[ALL].diff()>1e-8).sum().sum()
        sy=((y-y.mean())**2).sum()
        row.append(dict(design=name,pairs=len(f)-f.group_id.nunique(),increases=inc.sum(),
                        courses=f[inc].group_id.nunique(),increasing_predictions=violations,
                        SSE_min=loss,best_r2=1-loss/sy))
        for sub,g in [('all',f),('late',f[f.TAD>15])]:
            # 每患者等权。分窗时只在该窗中重算各键观测数。
            weights=(1/g.groupby('patient').MTX.transform('size')/g.patient.nunique()).to_numpy()
            compare(weights.sum(),1.)
            y=g.MTX.to_numpy()
            for arm in ['base','D','X','145','151','152']:
                p=g[arm].to_numpy()
                q=p/y
                rate.append(dict(design=name,region=sub,arm=arm,
                            R2=1-weights@((p-y)**2)/(weights@((y-weights@y)**2)),
                            H=100*weights@((q>.5)&(q<2)), MAPE=100*weights@abs(q-1)))
    render('monotone',row)
    render('equal_patient',rate)
    a=pd.read_csv(O/'v149'/'非线性剖面.csv')
    assert len(a)==180 and a.ok.all()
    b=a.sort_values('rmse').drop_duplicates(['year','parameter','sign','free'])
    assert len(b)==60
    u=b.pivot(index=['year','parameter','sign'],columns='free',values='rmse')
    assert (u[True]<u[False]).all()
    print("boundary",a.boundary.gt(0).sum(),b.boundary.gt(0).sum())
    render('profiles',b.groupby(['parameter','free']).rmse.median().reset_index())

def main():
    frames=audit()
    f=frames['t']
    assert np.array_equal(f['first'],~f.duplicated('group_id'))
    def count(x):
        g=x.groupby('group_id').size()
        return dict(n=len(x),patients=x.patient.nunique(),courses=len(g),one=int((g==1).sum()),
                    two=int((g==2).sum()),threeplus=int((g>=3).sum()))
    def both(x,k):
        return len(set(x.loc[x.TAD<=6,k])&set(x.loc[(x.TAD>6)&(x.TAD<=15),k]))
    render('coverage',[dict(sample=s,**count(x),paired=both(x,'group_id'),paired_patient=both(x,'patient'))
            for s,x in [('dev',frames['r42']),('forward',f),*list(f.groupby('fold'))]])
    rows=[]
    for design,df in frames.items():
        for a in ALL:
            z=metric(df.MTX.values,df[a].values)
            rows.append(dict(mode=design,arm=a,**z,PI=100*df[a+'cov'].mean()))
    render("models",rows)
    for design in ['r42','matched','t']:
        v=frames[design]
        y=v.MTX.values
        total=((y-y.mean())**2).sum()
        within=0
        groups=[]
        for k,msk in list(by_obs(v).items())[1:]:
            g=v.loc[msk]
            part=((g.MTX-g.MTX.mean())**2).sum()
            within+=part
            groups.append(dict(region=k,n=len(g),patients=g.patient.nunique(),SST=part,mean=g.MTX.mean(),
                       SE_X=((g.X-g.MTX)**2).sum(),SE_151=((g['151']-g.MTX)**2).sum()))
        render(design+' windows',groups)
        between=sum(t['n']*(t['mean']-y.mean())**2 for t in groups)
        compare(within+between,total)
        print(design,'between/total SST',between/total,'within_R2_151',1-np.square(v['151']-v.MTX).sum()/within)
    rows=[]
    for k,sub in [('all',f),*list(f.groupby('fold'))]:
        for lab,idx in by_obs(sub).items():
            part=sub[idx]
            if part.patient.nunique()<5:
                print('suppressed',k,lab,len(part))
                continue
            for a in ['base','D','X','145','147','148','150','151','152']:
                y=part.MTX.to_numpy()
                p=part[a].to_numpy()
                e=(p-y)**2
                z=pd.Series(e).groupby(part.patient.to_numpy()).sum().sort_values(ascending=False)
                q=p/y
                rows.append(dict(k=k,window=lab,arm=a,n=len(part),subjects=len(z),**metric(y,p),
                         top1=100*z.iloc[0]/z.sum(),top5=100*z.iloc[:5].sum()/z.sum(),
                         low=(q<=.5).sum(),high=(q>=2).sum(),under=100*np.maximum(1-q,0).mean(),
                         over=100*np.maximum(q-1,0).mean()))
    render('periods',rows)
    rows=[]
    for group,which in [('D_151',['D','151']),('base_D_X_151',A+['151']),('ten',ALL[3:]),('all13',ALL)]:
        for label,x in [('t',f),('r42',frames['r42']),('matched',frames['matched']),*list(f.groupby('fold'))]:
            for k,sel in by_obs(x).items():
                g=x[sel]
                if g.patient.nunique()<5:continue
                rows.append(dict(group=group,design=label,region=k,**band(g.MTX.to_numpy(),g[which].to_numpy())))
        y=f.MTX.values
        preds=f[which].values
        # 独立验证原尺度边界和两倍区间几何判定
        left=preds.min(axis=1)
        right=preds.max(axis=1)
        inside=(left<=y)&(y<=right)
        lower=np.where(inside,0,np.min((preds-y[:,None])**2,axis=1))
        test=band(y,preds)
        compare(test['SSE'],lower.sum())
        compare(test['best_H'],100*(inside|((preds>.5*y[:,None])&(preds<2*y[:,None])).any(1)).mean())
        alt=np.sort(pd.Series(lower).groupby(f.patient.to_numpy()).sum().values)[::-1]
        sums=np.column_stack([np.ones(len(y)),y,y*y,lower])
        tmp=pd.DataFrame(sums).groupby(f.patient.to_numpy()).sum().to_numpy()
        n,sy,ss,e=(tmp.sum(0)-tmp).T
        rem=1-e/(ss-sy**2/n)
        print('omit',group,rem.min(),rem.max(),'top1_top5',alt[0]/alt.sum(),alt[:5].sum()/alt.sum())
    render('envelope',rows)
    rows=[]
    late=f[f.TAD>15]
    for k,g in [('all',late),('first',late[late['first']]),('repeat',late[~late['first']]),
                ('15-21',late[late.TAD<=21]),('21-84',late[late.TAD.between(21,84,inclusive='right')]),
                ('84+',late[late.TAD>84])]:
        if g.patient.nunique()<5:continue
        for a in ['base','D','X','145','151','152']:
            q=g[a]/g.MTX
            rows.append(dict(group=k,arm=a,**count(g),H=100*((q>.5)&(q<2)).mean(),
                      MAPE=100*abs(q-1).mean(),over=100*np.maximum(q-1,0).mean(),
                      too_high=(q>=2).sum(),too_low=(q<=.5).sum()))
    render('late',rows)
    rows=[]
    for a,b in [('151','X'),('151','base'),('145','X'),('148','X'),('152','D'),('150','X'),('149','X'),('147','X')]:
        c=paired(f,a,b)
        if b!='base':
            saved=pd.read_csv(O/f'v{a}/相对D.csv')
            g=saved.query("profile=='full' and region=='all' and design=='t' and contrast==@tag",
                          local_dict={'tag':'N-'+b}).set_index('metric')
            for v in c:
                compare([v[k] for k in ('diff','low','high','omitmin','omitmax')],
                        g.loc[v['metric'],['delta','low95','high95','min_remove','max_remove']].to_numpy(float))
        rows.extend(c)
    render('paired',rows)
    # 同观测比较和窗口贡献。按相同患者重抽，同一患者的全部行同时留出。
    rows=[]
    for a in ['base','D','X','145','148','150','151','152']:
        z=f.assign(random=frames['matched'][a].values)
        rows.append(paired(z,a,'random')[0])
    render('matched',rows)
    rows=[]
    for a in ALL:
        pred=f[a].to_numpy()
        y=f.MTX.values
        budget=.2*((y-y.mean())**2).sum()
        sq=(pred-y)**2
        early=f.TAD<=15
        rows.append(dict(arm=a,budget=budget,need=sq.sum()-budget,share=sq[early].sum()/sq.sum(),
                      ceiling=1-.2*sq[early].sum()/budget,fraction_needed=(sq.sum()-budget)/sq.sum(),
                      early_SSE=sq[early].sum(),n_miss=(((pred<=y/2)|(pred>=y*2)) & ~early).sum()))
    render('budget',rows)
    shape_checks(frames)
    print('PASS')
if __name__=='__main__':
    main()
