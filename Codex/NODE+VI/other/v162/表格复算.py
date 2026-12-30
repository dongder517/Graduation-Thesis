from pathlib import Path
import csv,hashlib,subprocess
import pandas as pd,numpy as np
versions=range(158,163)
def read(i,name):
 return pd.read_csv(f"other/v{i}/{name}.csv")
def subset(i,a,design='t',region='all',fold='pooled'):
 return by[i].loc[(a,design,region,fold)]
by={}
direction={}
match={}
for i in versions:
 o=Path(f"other/v{i}")
 subprocess.run(["sha256sum","--quiet","-c",str(o/"锁定.sha256"),str(o/"runtime/frozen.sha256"),str(o/"runtime/checked.sha256")],check=True)
 by[i]=read(i,"分层指标").query("profile=='full' and weight=='obs'").set_index(['arm','design','region','fold'])
 direction[i]=read(i,"误差方向").query("profile=='full' and design=='t' and region=='gt15'").set_index('arm')
 match[i]=read(i,'迁移差异').query("profile=='full' and design=='r42' and region=='all'").set_index('arm')
 assert read(i,"负控").unchanged.all() and len(read(i,"访问记录"))==76
 assert not read(i,"判定").accept.any()
 w=read(162,'五轮权重复核').query('version==@i')
 assert len(w)==2 and w.verified.sum()==38 and w.splits.sum()==36 and not w.extra_individual_states.sum()
for a in ["base","D","X"]:
 for i in versions:
  pd.testing.assert_frame_equal(by[158].loc[a],by[i].loc[a],check_exact=True)
names=[('v119 base',158,'base'),('v123 D',158,'D'),('v133 X',158,'X')]+[(f'v{i}',i,'N') for i in versions]
table1=[]
table2=[]
table3=[]
for label,i,a in names:
 t=subset(i,a)
 r=subset(i,a,'r42')
 x=subset(i,a,region="0_6")
 y=subset(i,a,region="6_15")
 l=subset(i,a,region="gt15")
 m=match[i].loc[a]
 g=direction[i].loc[a]
 np.testing.assert_allclose(x.SSE+y.SSE+l.SSE,t.SSE)
 np.testing.assert_allclose(l.MAPE,g.under+g.over)
 np.testing.assert_allclose(l.H,100*(1-(g.low+g.high)/g.n))
 table1.append(f"|{label}|{r.R2:.6f}|{m.matched_R2:.6f}|{t.R2:.6f}|{t.H:.3f}|{t.MAPE:.3f}|{x.R2:.6f}|{y.R2:.6f}|{t.PI95:.3f}|")
 table2.append(f"|{label}|{x.SSE:,.2f}|{y.SSE:,.2f}|{l.SSE:,.2f}|{l.H:.3f}|{l.MAPE:.3f}|{int(g.low)} / {int(g.high)}|{g.under:.3f} / {g.over:.3f}|")
 if a=='N':
  name,contrast,parent='相对D','N-D','D'
  dif=read(i,name).query("profile=='full' and design=='t' and contrast==@contrast and region=='all'").set_index('metric')
  def fmt(k,d):
   z=dif.loc[k]
   return f"{z.delta:+.{d}f} [{z.low95:+.{d}f}, {z.high95:+.{d}f}]"
  table3.append(f"|{label} − {parent}|{fmt('R2',6)}|{fmt('H',3)}|{fmt('MAPE',3)}|")
  print(label,*(f"{subset(i,a,fold='t'+str(k)).R2:.5f}" for k in [2019,2021,2023]))
for tab in [table1,table2,table3]: print("\n".join(tab))
