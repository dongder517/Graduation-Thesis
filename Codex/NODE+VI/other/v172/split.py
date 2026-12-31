"""唯有本分折程序读取已锁定的开发表。持出行与 obs 映射写入评价器专用路径。"""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold

O = Path(__file__).resolve().parent
V = O.parents[1] / "code/v172/代码实现172"
D = V / "data"
expected = "2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020"


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def save(frame, path):
    payload = frame.to_csv(index=False, lineterminator="\n").encode()
    if path.exists():
        assert path.read_bytes()==payload, "已存在文件与当前分折不符"
    else:
        with path.open("xb") as h:
            h.write(payload)
    return digest(payload)


def generate(f):
    for s in (42,43,44):
        for i,(a,b) in enumerate(GroupKFold(5, shuffle=True, random_state=s).split(f, groups=f.patient)):
            yield f"r{s}_{i}",42+i,a,b
    for i,y in enumerate((2019,2021,2023)):
        a=np.flatnonzero(f.year<y)
        b=np.flatnonzero(f.year.between(y,y+1)&f.first_year.between(y,y+1))
        assert f.iloc[a].year.max() < f.iloc[b].year.min()
        yield f"t{y}",47+i,a,b


def run():
    raw = D/"tran_nn.csv"
    assert digest(raw.read_bytes()) == expected
    cfg = json.loads((V/"config.json").read_text())
    f = pd.read_csv(raw, float_precision="round_trip",dtype={"year":"int32","first_year":"int32"})
    assert (len(f),f.patient.nunique(),f.group_id.nunique(),f.obs.nunique()) == (5478,675,3049,5478)
    assert f.groupby("group_id").patient.nunique().eq(1).all()
    assert f.groupby("patient").first_year.nunique().eq(1).all() and (f.first_year<=f.year).all()
    excluded=cfg["data"]["test_ranks"]
    assert len(set(excluded))==76 and set(excluded).isdisjoint(f.patient)
    num=cfg["features"]
    base=num+["Gender","H"]
    plan=[f"{key}_{i}" for key in ("AMT","duration","lag") for i in range(3)]
    assert not f.isna().any().any() and np.isfinite(f.to_numpy()).all() and (f.MTX>0).all()
    assert f.TAD.ge(0).all() and f.TAD.eq(0).sum()==1
    assert f.groupby("group_id")[base+plan].nunique().le(1).all().all()
    assert f.groupby("group_id").TAD.diff().dropna().gt(0).all()
    assert (f[base]>0).all().all() and f.Gender.isin([1,2]).all()
    u=f.drop_duplicates("group_id")
    amt,dur,lag=[u[[f"{col}_{i}" for i in range(3)]].to_numpy() for col in ["AMT","duration","lag"]]
    assert (amt>=0).all() and (dur>=0).all() and (lag>=0).all()
    assert ((amt>0)==(dur>0)).all() and (amt[:,0]>0).all() and ((lag==0)&(amt>0)).any(1).all()
    assert not ((amt[:,2]>0)&(amt[:,1]==0)).any()
    # 在以停滴为零的坐标系中检查区间之并，不修改原分段。
    gaps,overlaps=[],[]
    for a,d,l in zip(amt,dur,lag):
        spans=sorted((-v-h,-v) for q,h,v in zip(a,d,l) if q>0)
        right=spans[0][1]
        delta=[]
        for start,end in spans[1:]:
            delta.append(start-right)
            right=max(right,end)
        gaps.append(sum(x>1e-9 for x in delta))
        overlaps.append(sum(x< -1e-9 for x in delta))
    diff=f.groupby("patient").year.min()-f.groupby("patient").first_year.first()
    assert diff.ge(0).all()
    def intersection(data):
        a=data[data.TAD<=6]
        b=data[(data.TAD>6)&(data.TAD<=15)]
        return {col:len(set(a[col])&set(b[col])) for col in ("group_id","patient")}
    audit=dict(ordered_obs=digest(f.obs.to_numpy("<i8").tobytes()),
        fields=list(f),gaps=int(sum(gaps)),gap_courses=int(np.count_nonzero(gaps)),
        overlaps=int(sum(overlaps)),overlap_courses=int(np.count_nonzero(overlaps)),
        segments={str(i):int(((amt>0).sum(1)==i).sum()) for i in [1,2,3]},
        course_across_years=int(f.groupby("group_id").year.nunique().gt(1).sum()),
        patient_across_years=int(f.groupby("patient").year.nunique().gt(1).sum()),
        first_year_earlier=int(diff.gt(0).sum()),max_year_diff=int(diff.max()),
        first_in_source_diff=int((f.groupby("patient").year.first()!=f.groupby("patient").first_year.first()).sum()),
        intersection=intersection(f))
    for x in ["full","reduced","private","pred"]:
        (D/x).mkdir(exist_ok=True)
    f=f.assign(first=~f.duplicated("group_id"),multi=f.AMT_1.gt(0))
    previous=O.parent/"v165/分折.csv"
    assert digest(previous.read_bytes())=="311dd5861da1473aaad0f39d7f042dcbb54bf99a4b8f633ae8162650dcf0d177"
    reference=pd.read_csv(previous,index_col='fold')
    manifests=[]
    cover={}
    windows={"t2019":(168,1518,249,1642),"t2021":(418,3626,222,1167),"t2023":(640,4945,34,235)}
    seen=set()
    for name,seed,a,b in generate(f):
        tr,va=f.iloc[a],f.iloc[b]
        years=tr.year.to_numpy()
        cut=min(np.unique(years)[:-1],key=lambda u:abs(2*(years<=u).sum()-len(years)))
        era=(years>cut).astype("int8")
        assert len(set(era))==2 and tr.groupby(era).patient.nunique().min()>=5
        assert set(tr.patient).isdisjoint(va.patient)
        if name in windows:
            assert (tr.patient.nunique(),len(tr),va.patient.nunique(),len(va))==windows[name]
            assert seen.isdisjoint(va.patient)
            seen.update(va.patient)
        cover.setdefault(name[:3] if name[0]=="r" else "forward",[]).extend(b)
        record=dict(fold=name,seed=seed,train_patients=tr.patient.nunique(),train_courses=tr.group_id.nunique(),
                    train_n=len(a),val_patients=va.patient.nunique(),val_courses=va.group_id.nunique(),val_n=len(b),
                    fit_obs=digest(tr.obs.to_numpy("<i8").tobytes()),query_obs=digest(va.obs.to_numpy("<i8").tobytes()))
        for profile,cols in (("full",base),("reduced",["Age","BSA2","BW","Gender","H"])):
            q=["group_id","TAD"]+cols+plan
            # 三类文件分别保存，不给查询文件附带患者、年份、采样计数或任何标签。
            fit=tr[["patient"]+q+["MTX"]]
            buf=fit.to_csv(index=False,lineterminator="\n").encode()
            assert digest(buf)==reference.loc[name,profile+"_fit"]
            record[profile+"_fit"]=save(fit.assign(era=era),D/profile/(name+".fit.csv"))
            record[profile+"_query"]=save(va[q],D/profile/(name+".query.csv"))
        labels=va[["obs","patient","group_id","year","TAD","MTX","first","multi"]].copy()
        record["held"]=save(labels,D/"private"/(name+".csv"))
        if name=="r42_0":
            # 负控的评价器真值副本故意置乱，训练/推理无权打开此文件。
            labels.MTX=np.random.default_rng(20261226).permutation(labels.MTX)
            assert not np.array_equal(labels.MTX,va.MTX)
            record["control"]=save(labels,D/"private"/"permuted.csv")
        manifests.append(record)
    for s in (42,43,44):
        assert sorted(cover[f"r{s}"])==list(range(5478))
    t=f.iloc[cover["forward"]]
    assert len(t)==t.obs.nunique()==3044 and t.patient.nunique()==505
    assert t.TAD.eq(0).sum()==0 and t.loc[t.TAD<=1].patient.nunique()==1 and (t.TAD<=1).sum()==2
    assert t.group_id.nunique()==1785 and len(seen)==505
    audit["forward_intersection"]=intersection(t)
    with (O/"准备核验.json").open("x") as fp:
        json.dump(audit,fp,ensure_ascii=False,indent=2)
        fp.write("\n")
    h=save(pd.DataFrame(manifests),O/"分折.csv")
    print(platform.python_version(),sklearn.__version__,raw.name,expected)
    print("PASS patients=675 courses=3049 observations=5478 forward=505/3044",h)
    print("TAD counts",pd.cut(f.TAD,[-1,6,15,21,84,np.inf]).value_counts(sort=False).tolist())
    print("no missing; BSA2 residual max",abs(f.BSA2-(.0061*f.H+.0124*f.BW-.0099)).max())
    print("max CLCR residual",abs(f.CLCR-(140-f.Age)*f.BW*88.4/(72*f.Cr)*np.where(f.Gender==2,.85,1)).max())


if __name__=="__main__":
    run()
