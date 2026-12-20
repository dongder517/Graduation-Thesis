"""Run in v49 after other/v51/development.py. Construct four further disjoint-by-patient 5-fold partitions."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v51"))
from development import load, save, data, np, pd, GroupKFold, ProcessPoolExecutor, stats, ResidualCalibrator, predict, patch


def read(d,i):
    if i<8:
        return data(d,i)
    return data(d,i,HERE)


def sets():
    return [list(range(5))]+[list(range(8+5*k,13+5*k)) for k in range(4)]


if __name__=="__main__":
    assert Path.cwd().name=="代码实现49"
    d=load()
    jobs=[]
    for k,indices in enumerate(sets()[1:]):
        groups=GroupKFold(5,shuffle=True,random_state=43+k)
        for j,(a,b) in enumerate(groups.split(d,groups=d.ID2)):
            assert d.ID2.iloc[a].nunique()==540 and set(d.ID2.iloc[a]).isdisjoint(d.ID2.iloc[b])
            jobs.append((d,indices[j],a,b,HERE,42+j))
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(save,jobs))
