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
V = O.parents[1] / "code/v116/代码实现116"
D = V / "data"
expected = "2ec0c1a4605e278ba82cce47a89181817d810118cf74e88d610480a20b08e020"


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def save(frame, path):
    payload = frame.to_csv(index=False, lineterminator="\n").encode()
    path.write_bytes(payload)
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
    for x in ["full","reduced","private","pred"]:
        (D/x).mkdir(exist_ok=True)
    f=f.assign(first=~f.duplicated("group_id"),multi=f.AMT_1.gt(0))
    manifests=[]
    cover={}
    for name,seed,a,b in generate(f):
        tr,va=f.iloc[a],f.iloc[b]
        assert set(tr.patient).isdisjoint(va.patient)
        cover.setdefault(name[:3] if name[0]=="r" else "forward",[]).extend(b)
        record=dict(fold=name,seed=seed,train_patients=tr.patient.nunique(),train_courses=tr.group_id.nunique(),
                    train_n=len(a),val_patients=va.patient.nunique(),val_courses=va.group_id.nunique(),val_n=len(b),
                    fit_obs=digest(tr.obs.to_numpy("<i8").tobytes()),query_obs=digest(va.obs.to_numpy("<i8").tobytes()))
        for profile,cols in (("full",base),("reduced",["Age","BSA2","BW","Gender","H"])):
            q=["group_id","TAD"]+cols+plan
            # 三类文件分别保存，不给查询文件附带患者、年份、采样计数或任何标签。
            record[profile+"_fit"]=save(tr[["patient"]+q+["MTX"]],D/profile/(name+".fit.csv"))
            record[profile+"_query"]=save(va[q],D/profile/(name+".query.csv"))
        labels=va[["obs","patient","group_id","year","TAD","MTX","first","multi"]].copy()
        bounds=tr.drop_duplicates("group_id").CLCR.quantile([.25,.50,.75]).to_numpy()
        record["clcr_cuts"]="/".join(map(str,bounds))
        labels["renal"]=np.searchsorted(bounds,va.CLCR,side="left")+1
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
    h=save(pd.DataFrame(manifests),O/"分折.csv")
    print(platform.python_version(),sklearn.__version__,raw.name,expected)
    print("PASS patients=675 courses=3049 observations=5478 forward=505/3044",h)
    print("TAD counts",pd.cut(f.TAD,[-1,6,15,21,84,np.inf]).value_counts(sort=False).tolist())
    print("no missing; BSA2 residual max",abs(f.BSA2-(.0061*f.H+.0124*f.BW-.0099)).max())
    print("max CLCR residual",abs(f.CLCR-(140-f.Age)*f.BW*88.4/(72*f.Cr)*np.where(f.Gender==2,.85,1)).max())


if __name__=="__main__":
    run()
