"""五轮评价后从冻结文件再复算汇总表。需授权开发环境，输出仅汇总。"""
import sys,subprocess
from pathlib import Path
import pandas as pd,numpy as np
sys.path.insert(0,str(Path("other/v168").resolve()))
from 误差诊断 import load
def read(i,n="分层指标"):
    return pd.read_csv(f"other/v{i}/{n}.csv")
versions=range(168,173)
data={}
for i in versions:
    o=Path(f"other/v{i}")
    subprocess.run(["sha256sum","--quiet","-c",str(o/"锁定.sha256"),str(o/"runtime/frozen.sha256"),str(o/"runtime/checked.sha256")],check=True)
    g=load(i)
    data[i]=g
    assert len(g)==3044
    if i>168:
        pd.testing.assert_frame_equal(g.drop(columns='p'),data[168].drop(columns='p'),check_exact=True)
    assert len(read(i,'访问记录'))==76 and read(i,'访问记录').verified.all()
    assert len(read(i,'负控'))==2 and read(i,'负控').unchanged.all()
    assert len(read(i,'盲诊断'))==144 and not read(i,'判定').accept.any()
    assert read(i,'权重检查').verified.sum()==38
    old=read(i).query("arm!='N'")
    pd.testing.assert_frame_equal(old,read(168).query("arm!='N'"),check_exact=True)
    for mask,s in [(g.TAD>=0,'all'),(g.TAD<=6,'0_6'),((g.TAD>6)&(g.TAD<=15),'6_15'),(g.TAD>15,'gt15')]:
        b=g[mask]
        y=b.MTX.to_numpy()
        e=b.p.to_numpy()-y
        q=b.p.to_numpy()/y
        a=read(i).query("profile=='full' and design=='t' and arm=='N' and region==@s and fold=='pooled' and weight=='obs'").iloc[0]
        np.testing.assert_allclose([a.R2,a.SSE,a.H,a.MAPE,a.bias],[1-e@e/((y-y.mean())**2).sum(),e@e,100*np.mean((q>.5)&(q<2)),100*np.mean(abs(q-1)),e.mean()],rtol=1e-10,atol=1e-9)
tables=[[],[],[],[],[]]
for i,a,label in [(168,'base','v119 base'),(168,'D','v123 D'),(168,'X','v133 X'),(165,'N','v165')]+[(i,'N',f'v{i}') for i in versions]:
    q=read(i).query("profile=='full' and weight=='obs' and arm==@a").set_index(['design','fold','region'])
    t=q.loc['t','pooled']
    u=t.loc['all']
    x,y,z=[t.loc[k] for k in ('0_6','6_15','gt15')]
    np.testing.assert_allclose(u.SSE,x.SSE+y.SSE+z.SSE)
    r=q.loc[('r42','pooled','all'),'R2']
    m=read(i,'迁移差异').query("profile=='full' and design=='r42' and arm==@a and region=='all'").iloc[0]
    tables[0].append(f'|{label}|{r:.6f}|{m.matched_R2:.6f}|{u.R2:.6f}|{u.H:.3f}|{u.MAPE:.3f}|{x.R2:.6f}|{y.R2:.6f}|{u.PI95:.3f}|')
    tables[1].append(f'|{label}|{x.SSE:.2f}|{y.SSE:.2f}|{z.SSE:.2f}|{y.bias:.3f}|{y.H:.3f}|{y.MAPE:.3f}|{z.MAPE:.3f}|')
    tables[2].append('|'+label+'|'+''.join(f"{q.loc[('t',f't{k}','all'),'R2']:.5f}|" for k in [2019,2021,2023]))
    if i in versions and a=='N':
        d=read(i,'相对v165').query("profile=='full' and design=='t'").set_index("window")
        def ci(k,w,n):
            r=d.loc[w]
            return f'{r[k]:+.{n}f} [{r[k+"_low"]:+.{n}f}, {r[k+"_high"]:+.{n}f}]'
        tables[3].append(f"|{label}|{ci('dR2','all',6)}|{ci('dSSE','0_6',1)}|{ci('dSSE','6_15',1)}|{ci('dMAPE','all',3)}|")
        h=read(i).query("profile=='reduced' and arm=='N' and region=='all' and design=='t' and weight=='obs' and fold=='pooled'").iloc[0]
        tables[4].append(f"|{label}|{h.R2:.6f}|{h.H:.3f}|{h.MAPE:.3f}|")
for t in tables:print('\n'.join(t))
