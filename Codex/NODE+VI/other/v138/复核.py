"""从 Codex/NODE+VI 运行。在独立评分完成后复算并与 v133 比较，输出仅限汇总。"""
from pathlib import Path
import hashlib

n=int(Path(__file__).resolve().parent.name[1:])
new=f"v{n}"
out=Path("other")/new
assert (out/"评价访问.csv").is_file() and __debug__
s=Path("other/v133/v133文献需求与指导.md").read_text()
assert hashlib.sha256(s.encode()).hexdigest()=="49228a208ab721e440cf81f0567d5fc76406129f297ee20363aebc32ddbb033d"
code=s.split("```python\n")[1].split("\n```")[0]
# 固定的复算程序在处理文件前启用断网保护。两次循环分别复核指标与区间。
part=code.split('t,r = db["t"]')[0].replace("range(128,133)",f"(133,{n})")
exec(compile(part,"复核","exec"))
n=int(new[1:])
d=Path("code")/new/f"代码实现{n}"
old=Path("code/v133/代码实现133/data")
ref=csv(Path("other/v133/预测冻结.csv")).set_index("tag")
keep=16
checked=0
for tag,row in csv(out/"预测冻结.csv").set_index("tag").iterrows():
    assert sha(d/"model"/(tag+".pt"))==row.weights
    if "_X_" not in tag:
        continue
    assert row.backbone==ref.loc[tag,"state"]
    if tag.endswith("_control"):
        continue
    profile,fold=tag.split("_X_")
    assert row.query==ref.loc[tag,"query"]
    query=d/"data"/profile/(fold+".query.csv")
    assert sha(query)==row.query
    mask=csv(query).TAD.to_numpy()<=keep
    pa,pb=[np.load(x/"pred"/(tag+".npy"),allow_pickle=False) for x in (old,d/"data")]
    np.testing.assert_array_equal(pa[mask],pb[mask])
    checked+=int(mask.sum())
print("unchanged query rows, counting repeated designs:",checked)
rows=[]
for ds in ("t","r42"):
    for reg,dat in windows(db[ds]).items():
        for name,values in zip(("R2","H","MAPE","SSE"),pair(dat,new,"v133").T):
            rows.append((ds,reg,name,*values))
pd.DataFrame(rows,columns=["design","region","metric","delta","low95","high95"]).to_csv(out/"相对v133.csv",index=False)
t=db["t"]
rows=[]
for label in ("base","D","v133",new):
    for reg,dat in [*windows(t).items(),*((f"{i}_{j}",t[(t.TAD>i)&(t.TAD<=j)]) for i,j in [(15,16),(16,32),(32,64),(64,84)])]:
        if len(dat)==0:
            continue
        ratio=dat[label]/dat.MTX
        rows.append((label,reg,dat.patient.nunique(),len(dat),*score(dat,label),int((ratio<=.5).sum()),int((ratio>=2).sum()),
                     ratio.median(),100*(ratio-1).clip(lower=0).mean(),100*(1-ratio).clip(lower=0).mean()))
table=pd.DataFrame(rows,columns="arm region patients n R2 H MAPE SSE SST low high median_ratio over under".split())
np.testing.assert_allclose(table.over+table.under,table.MAPE)
table.to_csv(out/"向前分解.csv",index=False)
print(table.query("arm==@new").round(5).to_string(index=False))
fit=csv(out/"增量诊断.csv")
assert (fit.final<=fit.start+1.e-7).all() and len(fit)==36
print(fit.select_dtypes("number").agg(["min","max"]).round(5).to_string())
print(fit.loc[fit.iloc[:,0].astype(str).str.startswith("full_X_t")].round(5).to_string(index=False))
print(csv(out/"判定.csv").query("profile=='full' and arm=='X'").round(6).to_string(index=False))
