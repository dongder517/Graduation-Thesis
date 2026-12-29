"""在评分和独立复算完成后归集公开结果并进行判定函数的故障注入。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from compare import O,KEY,ARMS,PROFILES,decision,sha

R=O/"runtime"
for file in ("frozen","checked"):
    for line in (R/(file+".sha256")).read_text().splitlines():
        h,path=line.split("  ",1)
        assert sha(Path(path))==h
for log in ["verify","transport"]:
    assert (R/(log+".log")).exists()
def read(k):
    return pd.read_csv(O/(k+".csv"))
m=read("分层指标")
x=m.set_index(KEY+["arm"])
ci=read("配对区间").set_index(KEY+["arm","metric"])
loo=read("逐人移除").set_index(KEY+["arm","metric"])
gate=read("判定")
contrast=read("相对D")
assert len(gate)==12
answer=decision(x,ci,loo,True)
assert answer.accept.tolist()==gate.accept.tolist()
assert not decision(x,ci,loo,False).accept.any()
assert not answer[answer.arm.ne("N")|answer.profile.ne("full")].accept.any()
# 固定合成通过样例，独立更改守门条件，避免只验证失败路径
for j,a in enumerate(ARMS):
    for s in ("r42","r43","r44","t"):
        for w in ("all","0_6","6_15","gt15","0_15"):
            x.loc[("full",s,"pooled",w,"obs",a),["R2","H","MAPE","SSE"]]=[.6+j*.01,50+j,80-j,150000-j*1000]
ci["low975"]=.01
loo["minimum"]=.01
loo["maximum"]=-5
assert decision(x,ci,loo,True).accept.sum()==2
cases=0
for dd,win,arm,metric in [("r44","all","N","R2"),("t","gt15","base","H"),("t","gt15","base","MAPE"),
                        ("t","0_6","X","SSE"),("t","6_15","N","SSE")]:
    k=("full",dd,"pooled",win,"obs",arm)
    value=x.at[k,metric]
    for bad in [np.nan,np.inf,-np.inf,None]:
        u=x.copy()
        if bad is None:
            u=u.drop(index=k)
        else:
            u.at[k,metric]=bad
        try:
            z=decision(u,ci,loo,True)
        except (AssertionError,KeyError):
            cases+=1
        else:
            assert not z.accept.any()
            cases+=1
assert cases==20
for d0,d6,ok in [(0,0,False),(1,-2,False),(-2,1,False),(-1,0,True),(0,-1,True)]:
    for w,d in [("0_6",d0),("6_15",d6)]:
        k=("full","t","pooled",w,"obs")
        x.loc[k+("N",),"SSE"]=x.loc[k+("X",),"SSE"]+d
    assert bool(decision(x,ci,loo,True).accept.any())==ok
print("Gate regression PASS",cases+5)
s=m.query("profile=='full' and fold=='pooled' and weight=='obs'").set_index(["design","region","arm"])
def row(a,d="t",w="all"):return s.loc[(d,w,a)]
r=row("N")
g=gate.query("profile=='full' and arm=='N'").set_index("design")
tag=O.name
best=bool(g.accept.all())
if best:raise RuntimeError("development screen passed: independent evaluation still needed")
proof=contrast.query("profile=='full' and design=='t' and contrast=='N-X'").set_index(["region","metric"])
lines=[f"# {tag} 第五步　开发评价","","**未晋级，保留 v119 base。** 旧测试集保持封存。以下是给定本疗程输注和查询时间的开发集折外结果。N 是本轮候选。两种设计共享开发队列，不能视为两次独立验证。","",
       "|臂|主五折 R²|向前 R²|向前 H %|向前 MAPE %|首窗 R²|次窗 R²|晚期 H %|晚期 MAPE %|","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for a in ARMS:
    b,h=row(a),row(a,"t","gt15")
    lines.append(f"|{a}|{row(a,'r42').R2:.6f}|{b.R2:.6f}|{b.H:.3f}|{b.MAPE:.3f}|{row(a,'t','0_6').R2:.6f}|{row(a,'t','6_15').R2:.6f}|{h.H:.3f}|{h.MAPE:.3f}|")
lines+=["","H 表示严格两倍命中率。合并向前 505 个患者键、1,785 疗程、3,044 点。首、次窗依次为 [0,6]、(6,15] 小时。前 15 h 仅 441 点，首窗 15 人 19 点，最后一个向前期无首窗点。显著性不能从单一分数判断。","",
        "## 直接比较","","向前 N 减 X，整患者配对重抽 5,000 次的双侧 95% 百分位区间。H、MAPE 差为百分点。只涵盖给定冻结预测的患者抽样不确定性。","",
        "|范围与指标|差值|下限|上限|逐患者移除最小值|最大值|","|---|---:|---:|---:|---:|---:|"]
for k in [("all","R2"),("all","H"),("all","MAPE"),("0_6","SSE"),("6_15","SSE"),("gt15","SSE")]:
    z=proof.loc[k]
    assert z.valid==5000
    lines.append(f"|{k[0]} {k[1]}|{z.delta:+.6f}|{z.low95:+.6f}|{z.high95:+.6f}|{z.min_remove:+.6f}|{z.max_remove:+.6f}|")
lines+=["","## 裁决","","相对 base，以双侧 97.5% 区间下限判定 ΔR²，逐项合取。","",
        "|设计|ΔR²|下限|ΔH|ΔMAPE|首窗与次窗 ΔSSE|移除最小 ΔR²|移除最大早窗 ΔSSE|通过|","|---|---:|---:|---:|---:|---|---:|---:|---|"]
for d in ["r42","t"]:
    z=g.loc[d]
    lines.append(f"|{d}|{z.dR2:+.6f}|{z.lower975:+.6f}|{z.dH:+.3f}|{z.dMAPE:+.3f}|{z.d0:+.2f} / {z.d6:+.2f}|{z.min_remove_R2:+.6f}|{z.max_remove_d15:+.2f}|{z.pass_design}|")
z=g.loc["t"]
lines+=["",f"替代分组 43、44 对 base 的 ΔR² 为 {z.r43:+.6f}、{z.r44:+.6f}。相对 base、D 的向前首窗、次窗、全程和晚期条件分别为 {z.retain_early}、{z.improve_mid}、{z.improve_forward}、{z.improve_late}。相对 X 双早窗条件为 {z.parent_ok}。", "",
        "## 迁移及校准","", "|向前起始年|人数|点数|X R²|N R²|N H %|N MAPE %|","|---|---:|---:|---:|---:|---:|---:|"]
for year in (2019,2021,2023):
    y=m.query("profile=='full' and design=='t' and fold==@f and weight=='obs' and region=='all'",local_dict={"f":f"t{year}"}).set_index("arm")
    b=y.loc["N"]
    lines.append(f"|{year}|{int(b.patients)}|{int(b.n)}|{y.loc['X','R2']:.6f}|{b.R2:.6f}|{b.H:.3f}|{b.MAPE:.3f}|")
a=read("迁移差异").query("profile=='full' and design=='r42' and region=='all' and arm=='N'").iloc[0]
lines+=["",f"同观测五折 R² 为 {a.matched_R2:.6f}，向前减同观测差为 {a.training_gap:+.6f} [{a.low95:+.6f}, {a.high95:+.6f}]。这一步包含时间、训练规模和人群差异。名义 95% 观测区间向前覆盖率为 {r.PI95:.3f}%，平均宽度 {r.PI_width:.4f}。","",
        "## 审计","", "沿用已核验的 v133 三臂 114 个冻结对照任务。新臂共 36 次正式拟合、2 次隔离置乱重训，76 个训练和推理子进程逐个核对访问路径。盲检表覆盖 144 个正式任务。拟合器只读本折训练表，推理只读查询与本折模型。标签置乱未改变初值、尺度、模型状态及点预测和区间。独立验证器逐行重算，合成判定回归测试 25 项通过。未发现所查路径的直接泄漏。无法验证实际身份排重、化验报告可得时刻和历史浓度驱动的给药调整。","",
        "详见[方案](方案.md)、[完整分层](分层指标.csv)、[对照差](相对D.csv)、[逐人移除](逐人移除.csv)、[判定](判定.csv)及[五轮预设](../v143/五轮预设.md)。"]
if tag=="v143":
    entries=[]
    for line in (R/"full_N.run.jsonl").read_text().splitlines():
        item=json.loads(line)
        for rec in item.get("probe") or []:
            entries.append(dict(fold=item["task"].split("_")[-1],epoch=rec["epoch"],gap8=rec["gradient_gap"][0],gap81=rec["gradient_gap"][1],**dict(zip(["risk8","risk81","risk625"],rec["risk"]))))
    assert len(entries)==9
    table=pd.DataFrame(entries).sort_values(["fold","epoch"])
    table.to_csv(O/"积分梯度.csv",index=False,mode="x")
    lines+=["",f"三个向前期各取三个训练检查点，81 点相对 625 点的梯度误差在 {int((table.gap81<table.gap8).sum())}/9 次小于 8 点。见[数值核对](积分梯度.csv)。这里检查第二阶段风险，和修订版最终精修目标的诊断不能直接按数值比较。"]
with (O/"开发评价.md").open("x") as out:out.write("\n".join(lines)+"\n")
print(lines[10])
