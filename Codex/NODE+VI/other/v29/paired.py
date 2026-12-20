"""Arithmetic averaging on patient-held development predictions after individual calibration."""
from renal import fold, summarize, load_and_clean_data, ProcessPoolExecutor, np


def branches(job):
    b,out=fold(job)
    m=out["raw",False]
    e=out["absolute",False]
    return b,{"both":(m+e)/2,"all":np.mean(list(out.values()),axis=0),
              "raw":m,"absolute":e}


if __name__=="__main__":
    d,_=load_and_clean_data()
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(branches,[(d,i) for i in range(5)]))
    summarize(results,d)
