"""设计阶段的二室模拟，不加载患者表。对两个外周投影和共同方向作剖面。"""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import pandas as pd

theta=np.log([4.52,18.4,2.18,.063])
def curve(x,t):
    cl,v1,v2,q=np.exp(x)
    v=q/v2
    k=cl/v1
    s=k+q/v1+v
    a=.5*(s+np.sqrt(s*s-4*k*v))
    b=k*v/a
    w=(a-v)/(a-b)
    def m(lam):
        return (-np.expm1(-3*lam)/(3*lam))*np.exp(-lam*t)
    return np.log(6000*(w*m(a)+(1-w)*m(b))/v1)

def design(t):
    def jac(h):
        return np.stack([(curve(theta+h*x,t)-curve(theta-h*x,t))/(2*h) for x in np.eye(4)],1)
    j=jac(1e-5)
    np.testing.assert_allclose(j,jac(2e-5),atol=2e-8)
    q=np.linalg.qr(j[:,:2])[0]
    b=j[:,2:]-q@(q.T@j[:,2:])
    d,u=np.linalg.eigh(b.T@b)
    a=u[:,1]*np.sign(u[1,1])
    ref=np.array([-1.,1.])/np.sqrt(2)
    return dict(V2=a[0],Q=a[1],weak=d[0],strong=d[1],D_retained=np.linalg.norm(b@ref)**2/d[1])

def profile(t,axis,delta):
    truth=curve(theta,t)
    mat=np.eye(4)[:,:3]
    mat[2:,2]=[axis[1],-axis[0]]
    def res(z):
        return (curve(theta+np.r_[0.,0.,axis*delta]+mat@z,t)-truth)/.10
    fits=[least_squares(res,[0.,0.,v],bounds=(-np.log(10),np.log(10)),max_nfev=1000) for v in (-.5,0.,.5)]
    assert all(f.success for f in fits)
    best=min(fits,key=lambda e:e.cost)
    return 2*best.cost,int(np.any(best.active_mask))

if __name__=='__main__':
    out=Path(__file__).parent
    rec=[]
    diag=[]
    for design_name,times in [('sparse',[12,24,48,72]),('early',[0,3,6,8,12,24,48,72]),
                              ('equal_count',[3,8,24,72])]:
        t=np.array(times,float)
        r=design(t)
        diag.append(dict(design=design_name,**r))
        if design_name=='sparse':
            fixed=np.array([r['V2'],r['Q']])
        for tag,axis in [('D',np.array([-1.,1.])/np.sqrt(2)),('common',np.ones(2)/np.sqrt(2)),('projection',fixed)]:
            for h in np.linspace(-.8,.8,33):
                gap,hit=profile(t,axis,h)
                rec.append(dict(design=design_name,axis=tag,shift=h,D2=gap,boundary=hit))
    pd.DataFrame(diag).to_csv(out/'设计灵敏度.csv',index=False,mode='x')
    pd.DataFrame(rec).to_csv(out/'剖面模拟.csv',index=False,mode='x')
