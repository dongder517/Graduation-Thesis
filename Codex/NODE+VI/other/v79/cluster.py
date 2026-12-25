"""Patient weighting diagnostics on development outcomes."""
from pathlib import Path
import sys
import numpy as np
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parents[1]/"v67")]
from validation import load
d=load()
n=d.groupby("ID2").size()
print("patient records",n.quantile([0,.25,.5,.75,.9,.99,1]).values,"max share",n.max()/len(d))
for a,b in [(-1,6),(6,15),(21,84),(84,np.inf),(-1,np.inf)]:
    x=d[(d.TAD>a)&(d.TAD<=b)]
    g=x.groupby("ID2").size()
    count=x.ID2.map(n)
    print(a,b,len(x),len(g),"effective",len(x)**2/sum(g**2),"max",g.max(),"overall row freq median",np.median(count),"gm",np.exp(np.mean(np.log(x.MTX))),np.exp(np.average(np.log(x.MTX),weights=1/count)))
