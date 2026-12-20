"""Check independent matrix exponentials on development rows, no test labels."""
from external import load, properties, spectral, np
from scipy.linalg import expm


def direct(f,name):
    params=properties(f,name)
    out=[]
    for j,(_,row) in enumerate(f.iterrows()):
        cl,v1,v2,v3,q2,q3=[np.broadcast_to(a,(len(f),))[j] for a in params]
        h=np.zeros((4,4))
        h[:3,:3]=np.array([[-cl-q2-q3,q2,q3],[q2,-q2,0],[q3,0,-q3]])/[v1,v2,v3]
        total=0
        for c in f.filter(regex="^AMT_[0-9]+$"):
            if row[c]>0:
                dur=row["duration"+c[3:]]
                h[0,3]=row[c]/dur
                end=expm(h*dur)[:3,3]
                total+=(expm(h[:3,:3]*(row.TAD+row["lag"+c[3:]]))@end)[0]/v1
        out.append(total)
    return out


if __name__=="__main__":
    d=load().drop(columns="MTX")
    f=d.loc[d.TAD.between(4,18)]
    for name in ["arshad","blackman"]:
        p=spectral(f,name)
        ref=direct(f,name)
        np.testing.assert_allclose(p,ref,rtol=1e-10,atol=1e-11)
        print(name,len(f),abs(p-ref).max())
