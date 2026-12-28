"""全批训练。训练疗程的变分参数不进入预测模型或验证流程。"""
import hashlib
import numpy as np
import pandas as pd
import torch

from data_process import ARM, _cfg, create_dataset_tensors
from model import prior_point, correlate_effects, prior_samples, NeuroPK_Phase2, kl_divergence_standard_normal, reparameterize


def set_seed(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)


def reconstruction(pred, target, log_noise):
    y = target.double()[:, None].log()
    z = (y-pred.log()) / log_noise.exp()
    pi = _cfg["model"]["wide_probability"]
    k = _cfg["model"]["wide_ratio"]
    narrow = np.log1p(-pi) - .5*z.square()
    wide = np.log(pi/k) - .5*(z/k).square()
    loss = y + log_noise - torch.logaddexp(narrow, wide)
    return loss.mean(1).sum()


def train_phase1(train):
    inputs, target = train
    model_p2 = NeuroPK_Phase2(completed=False)
    model_p2.init_digest = hashlib.sha256(b"".join(
        k.encode()+v.numpy().tobytes() for k,v in model_p2.state_dict().items())).hexdigest()
    cfg = _cfg["train_phase1"]
    optimizer = torch.optim.Adam(model_p2.parameters(), lr=cfg["lr"])
    for _ in range(cfg["epochs"]):
        optimizer.zero_grad()
        pred, penalty = model_p2(inputs, 0., regularize=True)
        loss = reconstruction(pred, target, model_p2.log_noise) / len(target) + penalty
        if not torch.isfinite(loss):
            raise FloatingPointError("训练目标非有限值")
        loss.backward()
        optimizer.step()
    return model_p2


def combine_effects(patient, occasion, index):
    between, within = _cfg["cl_variances"]
    rho = between / (between + within)
    u = correlate_effects(patient, False)[index]
    cl = rho**0.5 * u[..., :1] + (1-rho)**0.5 * occasion
    return torch.cat([cl, u[..., 1:]], dim=-1)


def decision_loss(prior, target):
    cfg = _cfg["train_phase2"]
    ratio = prior / target
    d = ratio.log()
    b = np.log(2.)
    s = cfg["coverage_width"] * b
    hit = torch.sigmoid((b-d)/s) - torch.sigmoid((-b-d)/s)
    a = cfg["relative_width"]
    relative = ((ratio-1).square()+a*a).sqrt() - a
    return (relative + 1 - hit).mean()


class PosteriorEncoder(torch.nn.Module):
    """仅用于训练群体模型，不序列化，也不对验证或固定患者调用。"""
    def __init__(self):
        super().__init__()
        dim = _cfg["local"]["hidden"]
        self.obs = torch.nn.Sequential(torch.nn.Linear(2, dim), torch.nn.Tanh())

        def head(width, count):
            last = torch.nn.Linear(dim, count)
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)
            return torch.nn.Sequential(torch.nn.Linear(width, dim), torch.nn.Tanh(), last)

        self.patient = head(dim+2, 8)
        self.occasion = head(dim+1, 3)

    @staticmethod
    def pool(x, ids):
        size = torch.bincount(ids).to(x)[:, None]
        sums = x.new_zeros(len(size), x.shape[1]).index_add(0, ids, x)
        return torch.cat([sums/size, size.log1p()], 1)

    def forward(self, observations, course_id, patient_id):
        course = self.pool(self.obs(observations), course_id)
        patient = self.pool(course, patient_id)
        mean, log_var, loading = self.occasion(course).chunk(3, 1)
        return self.patient(patient).chunk(2, 1), (mean, log_var), loading


def train_phase2(model_p2, train, patient_index):
    inputs, target = train
    cfg = _cfg["train_phase2"]
    n = len(patient_index)
    with torch.no_grad():
        baseline = model_p2.eval()(inputs, 0.)[:, 0]
        residual = target.double().log() - baseline.log()
        observations = torch.stack([inputs[-1].log1p()/4, residual], 1).float()
    encoder = PosteriorEncoder()
    local_params = list(encoder.parameters())

    def variational_loss():
        patient, occasion, loading = encoder(observations, inputs[3], patient_index)
        u = reparameterize(*patient, cfg["n_samples"])
        v = reparameterize(*occasion, cfg["n_samples"])
        common = (u[..., :1]-patient[0][:, None, :1]) * (-.5*patient[1][:, None, :1]).exp()
        v = v + loading[:, None] * common[patient_index]
        z = combine_effects(u, v, patient_index)
        pred, penalty = model_p2(inputs, z, regularize=True)
        kl = sum(kl_divergence_standard_normal(*q).sum() for q in (patient, occasion))
        kl = kl + .5*loading.square().sum()
        return (reconstruction(pred, target, model_p2.log_noise) + kl) / n + penalty

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_cfg["local"]["seed"])
        model_p2.eval().requires_grad_(False)
        local = torch.optim.Adam(local_params, lr=cfg["vi_lr"])
        for _ in range(_cfg["local"]["steps"]):
            local.zero_grad()
            variational_loss().backward()
            local.step()
        model_p2.train().requires_grad_(True)

    optimizer = torch.optim.Adam([{"params": model_p2.parameters(), "lr": cfg["lr"]},
                                  {"params": local_params, "lr": cfg["vi_lr"]}])
    scale = target.std(unbiased=False)
    eps, weights = prior_samples()
    for _ in range(cfg["epochs"]):
        model_p2.train()
        optimizer.zero_grad()
        loss = variational_loss()
        prior = prior_point(model_p2(inputs, eps), weights)
        err = (prior - target) / scale
        risk = 2 * err.square() / (torch.sqrt(1 + err.square()) + 1)
        loss = loss + cfg["risk_weight"] * risk.mean() + decision_loss(prior, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("训练目标非有限值")
        loss.backward()
        optimizer.step()
    return model_p2


def refine_population(model, train, n_patients):
    cfg = _cfg["refine"]
    inputs, target = train
    model.eval().requires_grad_(False)
    params = [model.net.head.bias, model.net.velocity.bias]
    dim = sum(a.numel() for a in params)
    cutoff = max(1., (n_patients/(dim+np.log(n_patients)))**.5)
    anchor = [a.detach().clone() for a in params]
    for a in params:
        a.requires_grad_(True)
    z, w = prior_samples()
    y = target.double()
    scale = y.std(unbiased=False)
    optim = torch.optim.LBFGS(params, max_iter=cfg["steps"], line_search_fn="strong_wolfe")

    def closure():
        optim.zero_grad()
        concentration, penalty = model(inputs, z, regularize=True)
        prior = prior_point(concentration, w)
        u = (prior-y)/scale
        d = (prior/y).log()
        width = cfg["log_width"]
        robust = 2*u.square()/((1+(u/cutoff).square()).sqrt()+1)
        robust = robust + (d.square()+width**2).sqrt()-width
        risk = robust.mean() + decision_loss(prior, y)
        ridge = sum((a-b).square().sum() for a, b in zip(params, anchor))
        objective = risk + .5*cfg["ridge"]*ridge + penalty
        objective.backward()
        return objective

    assert dim == 13 and [p for p in model.parameters() if p.requires_grad] == params
    fixed = {k:t.clone() for k,t in model.state_dict().items()
             if k not in ("net.head.bias","net.velocity.bias")}
    initial = optim.step(closure).item()
    final = closure().item()
    assert all(torch.equal(model.state_dict()[k],v) for k,v in fixed.items())
    if not np.isfinite(final) or final > initial + 1e-6:
        raise RuntimeError("群体目标优化失败")
    return model.requires_grad_(True)


def refine_clock(model,train):
    """先拟合原 D。第二阶段只学习时钟基函数系数，绝不在查询时更新。"""
    cfg=_cfg["refine"]
    model.eval().requires_grad_(False)
    inputs,y=train
    y=y.double()
    static,clinical,seg,ix,t=inputs
    nodes,w=prior_samples()
    fixed={k:v.clone() for k,v in model.state_dict().items()}
    loc,rates=model.net(static,clinical,seg)
    params=loc[:,None]+model.omega*nodes
    solver=model.ode_solver
    before=prior_point(model(inputs,nodes),w)
    solver.attach()
    sections=[(t>0)&(t<=8),(t>8)&(t<=16),(t>16)&(t<=64),t>64]
    assert all(mask.any() for mask in sections)
    marker=solver.marker(params)
    assert all(marker[ix[mask]].std()>0 for mask in sections)
    assert (marker-solver.marker(loc[:,None])).abs().max()<2e-6
    scales=[y[mask].square().mean().sqrt() for mask in sections[:2]]
    opt=torch.optim.LBFGS([solver.adjust],max_iter=cfg["steps"],line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        prior=prior_point(solver(params,seg,ix,t,rates),w)
        terms=[]
        for mask,scale in zip(sections[:2],scales):
            u=(prior[mask]-y[mask])/scale
            terms.append((2*u.square()/((1+u.square()).sqrt()+1)).mean())
        terms.extend(decision_loss(prior[mask],y[mask]) for mask in sections[2:])
        risk=sum(terms)
        loss=risk+.5*cfg["ridge"]*solver.adjust.square().sum()
        assert torch.isfinite(loss)
        loss.backward()
        return loss

    first=opt.step(closure).item()
    assert closure().item()<=first+1e-6
    assert all(torch.equal(model.state_dict()[k],p) for k,p in fixed.items())
    assert solver.adjust.abs().max()<15
    after=prior_point(model(inputs,nodes),w)
    unchanged=(t==0)|(t==8)|(t==16)|(t==64)
    assert torch.equal(before[unchanged],after[unchanged])
    model.requires_grad_(True)


def fit_base(frame, scaler):
    train = create_dataset_tensors(frame, scaler)
    group = frame.drop_duplicates("group_id").patient
    patient_index = torch.tensor(pd.factorize(group)[0])
    model_p2 = train_phase1(train)
    model_p2 = train_phase2(model_p2, train, patient_index)
    model_p2=refine_population(model_p2, train, group.nunique())
    if ARM=="X":
        refine_clock(model_p2,train)
    return model_p2
