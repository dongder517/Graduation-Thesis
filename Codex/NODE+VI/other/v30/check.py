"""Run from v30. Compare production finite differences to exact AD on synthetic regimens."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
import numpy as np
from model import NeuroPK_Phase2
from predict import typical_concentration


def check():
    model=NeuroPK_Phase2()
    cli=torch.tensor([[98.,40.,60.],[70.,36.,61.]],dtype=torch.double)
    segments=torch.tensor([[[9500.,2.5,0.],[0.,0.,0.]],[[2100.,.5,3.],[12000.,3.,0.]]],dtype=torch.double)
    idx=torch.tensor([0,0,0,1,1,1])
    tad=torch.tensor([0.,9.,21.,3.,6.,17.],dtype=torch.double)
    ref,sd=typical_concentration(model,(None,None,cli,segments,idx,tad))
    v=torch.tensor([[4.91,18.4,2.18,.063],[4.91*(70/98)**.49*(36/40)**.35*.89,18.4,2.18,.063]],dtype=torch.double)
    def f(x):
        return model.ode_solver(v.log()[:,None]+x,segments,idx,tad)[:,0].log()
    a=torch.zeros(4,dtype=torch.double)
    exact=torch.autograd.functional.jacobian(f,a)
    scale=(exact.square() @ a.new_tensor([.042754+.059220,.037696,.088392,.152580])+.401**2).sqrt()
    np.testing.assert_allclose(ref,f(a).exp(),rtol=1e-12)
    np.testing.assert_allclose(sd,scale,rtol=1e-6)
    print("PASS derivative and scale",max(abs(sd-scale.numpy())))


if __name__=="__main__":
    check()
