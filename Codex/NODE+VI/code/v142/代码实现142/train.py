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
    z = d if ARM == "X" else ratio - 1
    relative = (z.square()+a*a).sqrt() - a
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


def refine_rates(model,train):
    """冻结主网络和所有药代参数，只在训练者的先验预测上估计群体速率增量。"""
    cfg=_cfg["adapt"]
    inputs,y=train
    x,clinical,seg,ix,t=inputs
    model.eval().requires_grad_(False)
    fixed={k:v.clone() for k,v in model.state_dict().items()}
    net=model.net
    mask=t>=0.
    with torch.no_grad():
        loc,raw=net(x,clinical,seg)
        nodes,w=prior_samples(3)
        theta=loc[:,None]+model.omega*nodes
    net.attach()
    a=net.adapt
    y=y[mask].double()
    t=t[mask]
    ix=ix[mask]
    def forecast():
        r=net.adapt_rates(raw,loc,clinical)
        c=model.ode_solver(theta,seg,ix,t,r)
        return prior_point(c,w,inference=True)
    def objective():
        p=forecast()
        q=p/y
        d=q.log()
        b=np.log(2.)
        s=b*_cfg["train_phase2"]["coverage_width"]
        hit=((b-d)/s).sigmoid()-((-b-d)/s).sigmoid()
        w0=_cfg["train_phase2"]["relative_width"]
        z=torch.where(d<0,d,q-1)
        late=(z.square()+w0**2).sqrt()-w0+1-hit
        def normalized(mask):
            sy=y[mask]
            assert sy.numel()>1
            return (p[mask]-sy).square().sum()/(sy-sy.mean()).square().sum()
        risk=normalized(t<=6)+normalized((t>6)&(t<=15))+late[t>15].mean()
        return risk+.5*cfg["ridge"]*a.square().sum()
    def sensitivity():
        # 只针对新增参数。开方权重不在这里，报告未正则化对数预测的局部灵敏度。
        with torch.no_grad():
            cols=[]
            old=a.clone()
            for i in range(a.numel()):
                a[i]=old[i]+1.e-4
                hi=forecast().log()
                a[i]=old[i]-1.e-4
                lo=forecast().log()
                a.copy_(old)
                cols.append((hi-lo)/2.e-4)
            j=torch.stack(cols,1)
            val=torch.linalg.svdvals(j)
            assert torch.isfinite(val).all() and val[-1]>1.e-9
            return float(val[-1]),float(val[0]/val[-1]),j
    v0,c0,_=sensitivity()
    opt=torch.optim.LBFGS([a],max_iter=cfg["steps"],line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss=objective()
        assert torch.isfinite(loss)
        loss.backward()
        return loss
    initial=opt.step(closure).item()
    final=closure().item()
    v1,c1,j1=sensitivity()
    # 对数药代参数的共同平移。速度保持固定，四个方向只用于诊断。
    with torch.no_grad():
        r=net.adapt_rates(raw,loc,clinical)
        def logpk(delta):
            c=model.ode_solver(theta.double()+delta,seg,ix,t,r)
            return prior_point(c,w,inference=True).log()
        h=1.e-4
        basis=torch.eye(4,dtype=torch.float64)*h
        jac=torch.stack([(logpk(e)-logpk(-e))/(2*h) for e in basis],1)
        def overlap(m):
            b=jac[m]
            z=j1[m]
            u,s,_=torch.linalg.svd(b,full_matrices=False)
            assert s[-1]>1.e-9
            remainder=z-u@(u.T@z)
            rp=torch.linalg.svdvals(remainder)
            # 列空间与 PK 列空间的最小主角正弦，仅对全列秩设计计算。
            x,sx,_=torch.linalg.svd(z,full_matrices=False)
            assert sx[-1]>1.e-9
            sine=torch.linalg.svdvals(x-u@(u.T@x))[-1]
            cosine=(b[:,0]@b[:,1])/(b[:,0].norm()*b[:,1].norm())
            return dict(pk_cond=float(s[0]/s[-1]),cos_CL_V1=float(cosine),
                        orth_min=float(rp[-1]),sine=float(sine))
        info=overlap(t>=0)
    assert np.isfinite(final) and final<=initial+1.e-7
    assert all(torch.equal(model.state_dict()[k],v) for k,v in fixed.items())
    model.adapt_log=dict(n=len(t),start=initial,final=final,sv0=v0,sv1=v1,cond0=c0,cond1=c1,**info,
                         **{f"a{j}":float(u) for j,u in enumerate(a.detach())})


def fit_base(frame, scaler):
    train = create_dataset_tensors(frame, scaler)
    group = frame.drop_duplicates("group_id").patient
    patient_index = torch.tensor(pd.factorize(group)[0])
    model_p2 = train_phase1(train)
    model_p2 = train_phase2(model_p2, train, patient_index)
    model_p2=refine_population(model_p2, train, group.nunique())
    if ARM=="X":
        refine_rates(model_p2,train)
    return model_p2
