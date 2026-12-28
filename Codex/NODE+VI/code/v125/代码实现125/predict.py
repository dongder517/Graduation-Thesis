"""新患者只对群体先验积分。观测混合区间与先验点估计各自计算。"""
import numpy as np
import torch
from data_process import _cfg, create_inputs, require
from model import prior_samples, prior_point


@torch.no_grad()
def prior_mean(model_p2, inputs):
    model_p2.eval()
    eps, weights=prior_samples(_cfg["predict"]["order"])
    return prior_point(model_p2(inputs,eps),weights,inference=True)


def predictive_interval(log_c, w, sigma):
    cfg=_cfg["model"]
    pi,k=cfg["wide_probability"],cfg["wide_ratio"]
    radius=sigma.reshape(-1) if sigma.ndim else sigma
    assert sigma.ndim==0 or sigma.shape==(len(log_c),1)
    def cdf(x):
        z=(x[:,None]-log_c)/sigma
        return ((1-pi)*torch.special.ndtr(z)+pi*torch.special.ndtr(z/k)) @ w
    def quantile(q):
        a=log_c.amin(1)-10*k*radius
        b=log_c.amax(1)+10*k*radius
        for _ in range(48):
            mid=.5*(a+b)
            left=cdf(mid)<q
            a,b=torch.where(left,mid,a),torch.where(left,b,mid)
        x=.5*(a+b)
        assert (cdf(x)-q).abs().max()<1e-8
        return x.exp()
    return quantile(.025),quantile(.975)


@torch.no_grad()
def forecast(m, inputs):
    m.eval()
    eps,w=prior_samples(3)
    c=m(inputs,eps)
    assert c.shape==(len(inputs[-1]),81) and torch.isfinite(c).all() and (c>0).all()
    p=prior_point(c,w,inference=True)
    w=w.double()
    w=w/w.sum()
    assert ((c@w)>=(c.log()@w).exp()*(1-1e-12)).all()
    lo,hi=predictive_interval(c.log(),w,m.observation_log_sd(inputs[-1]).exp().double())
    assert all(torch.isfinite(x).all() and (x>0).all() for x in (p,lo,hi))
    assert (hi>lo).all()
    return p,lo,hi


def predict_test(model_p2, frame, scaler):
    p=prior_mean(model_p2, create_inputs(frame, scaler)).numpy()
    require(len(p)==len(frame) and np.isfinite(p).all() and (p>0).all(),"无效预测")
    return p
