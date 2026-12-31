"""神经参数化二室 ODE 与 log PK 随机效应。"""
import numpy as np
import torch
from torch import nn

from data_process import ARM, PROFILE, _cfg, features

_MODEL = _cfg["model"]


class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, token_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features+1, token_dim))
        self.bias = nn.Parameter(torch.empty(num_features+1, token_dim))
        self.sex = nn.Embedding(2, token_dim)
        for p in (self.weight, self.bias, self.sex.weight):
            nn.init.uniform_(p, -token_dim**-.5, token_dim**-.5)

    def forward(self, x, sex):
        cls = self.weight[:1].expand(len(x), 1, -1)
        tokens = torch.cat([x[..., None]*self.weight[1:], self.sex(sex)[:, None]], 1)
        return torch.cat([cls, tokens+self.bias], 1)


class FTTransformerStaticEncoder(nn.Module):
    """一个块。末层只需 CLS 查询，首个注意力残差支路无预归一化。"""
    def __init__(self, num_features, token_dim):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, token_dim)
        self.attn = nn.MultiheadAttention(token_dim, _MODEL["n_heads"], _MODEL["dropout"],
                                          batch_first=True)
        hidden = int(4*token_dim/3)
        self.ff = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 2*hidden))
        self.proj = nn.Sequential(nn.Dropout(_MODEL["dropout"]), nn.Linear(hidden, token_dim))
        self.norm = nn.LayerNorm(token_dim)

    def forward(self, x, sex):
        t = self.tokenizer(x, sex)
        h = t[:, 0] + self.attn(t[:, :1], t, t, need_weights=False)[0][:, 0]
        u, v = self.ff(h).chunk(2, dim=-1)
        return self.norm(h + self.proj(u * v.relu())).relu()


class FTDispositionEncoder(nn.Module):
    def __init__(self, static_dim):
        super().__init__()
        d = _MODEL["token_dim"]
        self.static_encoder = FTTransformerStaticEncoder(static_dim, d)
        self.head = nn.Linear(d, 4)
        self.velocity = nn.Linear(d, len(_MODEL["hours"])-1)
        for layer in [self.head, self.velocity]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.gate = nn.Linear(2, d)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.register_buffer("baseline", torch.tensor(_MODEL["pk_init"]).log())

        if ARM == "N":
            self.register_buffer("projection",torch.zeros(2,dtype=torch.double))
            self.shift=nn.Parameter(torch.zeros(()))
            self.learn_projection=False

    def size_residual(self, clinical, raw):
        b=(clinical[:,1].double()/1.97).log()
        if self.learn_projection:
            mean=b.mean()
            x=b-mean
            assert (x@x)>0
            k=(x@raw.double())/(x@x)
        else:
            mean,k=self.projection
        return (raw.double()-k*(b-mean)).to(raw.dtype)

    @torch.no_grad()
    def freeze_projection(self, static, clinical):
        assert self.learn_projection and not self.training
        b=(clinical[:,1].double()/1.97).log()
        x=b-b.mean()
        e=self.static_encoder(static,clinical[:,-1].long()-1)
        raw=self.head(e)[:,1]
        k=(x@raw.double())/(x@x)
        self.projection.copy_(torch.stack([b.mean(),k]))
        ref=self.size_residual(clinical,raw)
        self.learn_projection=False
        assert torch.equal(ref,self.size_residual(clinical,raw))

    def typical(self, clinical):
        value=self.reference(clinical)
        if ARM=="N" and not self.learn_projection:
            x=(clinical[:,1].double()/1.97).log()-self.projection[0]
            change=(self.shift*x).to(value.dtype)
            return torch.cat([value[:,:1],value[:,1:2]+change[:,None],value[:,2:]],1)
        return value

    def reference(self, clinical):
        if PROFILE == "reduced":
            age, bsa, dubois, sex = clinical.unbind(-1)
            offset = self.baseline.expand(len(age), -1).clone()
            offset[:, 0] += (-0.18 * (age/58).log() + .23 * (dubois/1.73).log()
                             + torch.log1p(-.16 * (sex == 2)))
            offset[:, 1:] += (bsa / 1.97).log()[:, None]
            return offset
        age, bsa, dubois, cr, sex = clinical.unbind(-1)
        offset = self.baseline.expand(len(age), -1).clone()
        offset[:, 0] += (-0.49 * (cr / (88.4*0.74)).log() - 0.18 * (age / 58).log()
                         + 0.23 * (dubois / 1.73).log() + torch.log1p(-0.16 * (sex == 2)))
        offset[:, 1:] += (bsa / 1.97).log()[:, None]
        return offset

    def forward(self, x_static, clinical, segments):
        e = self.static_encoder(x_static, clinical[:, -1].long()-1)
        amt, duration, lag = segments.unbind(-1)
        span = (duration+lag).amax(1)
        center = (amt*(lag+.5*duration)).sum(1)/amt.sum(1)
        shape = torch.stack([(span/3.).log(), 2*center/span-1], 1)
        clock_input = e * (2*self.gate(shape).sigmoid())
        velocity = self.velocity(clock_input).tanh().exp()
        rates = torch.cat([torch.ones_like(velocity[:, :1]), velocity], 1)
        residual = self.head(e)
        if ARM in ("D","X","N"):
            a,b=residual[:,2:]-self.head.bias[2:],self.head.bias[2:]
            d=(a[:,1]-a[:,0])*.5
            residual=torch.cat([residual[:,:2],torch.stack([-d,d],1)+b],1)
        if ARM == "N":
            volume=self.size_residual(clinical,residual[:,1])
            residual=torch.cat([residual[:,:1],volume[:,None],residual[:,2:]],1)
        return self.typical(clinical) + residual, rates


class DifferentiableTwoCompSolver(nn.Module):
    """停滴前逐段积分，停滴后 dA/dt = r(t,x) K A。"""
    def __init__(self):
        super().__init__()
        self.register_buffer("knots", torch.tensor(_MODEL["hours"], dtype=torch.float64))

    def clock(self, rates, index, tad):
        r = rates[index].double()
        widths = self.knots.diff()
        elapsed = (tad[:, None] - self.knots).clamp_min(0.)
        d = torch.minimum(elapsed[:, :-1], widths)
        area = d * (r[:, :-1] + .5*r.diff(dim=1)*d/widths)
        tau = area.sum(1) + elapsed[:, -1]*r[:, -1]
        return tau

    def forward(self, params, segments, index, tad, rates):
        tau = self.clock(rates, index, tad)
        cl, v1, v2, q = params.double().exp().unbind(-1)
        k10, k12, k21 = cl / v1, q / v1, q / v2
        total = k10 + k12 + k21
        alpha = (total + (total.square() - 4 * k10 * k21).sqrt()) / 2
        beta = k10 * k21 / alpha
        weight = (alpha - k21) / (alpha - beta)
        amt, duration, lag = segments.double()[:, None].unbind(-1)

        def component(rate):
            rd = rate.unsqueeze(-1) * duration.clamp_min(1e-8)
            end = (amt * (-torch.expm1(-rd) / rd) * torch.exp(-rate.unsqueeze(-1) * lag)).sum(-1)
            return end[index] * torch.exp(-rate[index] * tau[:, None])

        return (weight[index] * component(alpha) + (1 - weight[index]) * component(beta)) / v1[index]


def correlate_effects(z, marginal):
    a, b, cov = _cfg["reference_covariance"]
    c = cov / (a*b)**.5
    if marginal:
        between, within = _cfg["cl_variances"]
        c *= (between/(between+within))**.5
    cl, v1, v2, q = z.unbind(-1)
    return torch.stack([cl, c*cl + (1-c*c)**.5*v1, v2, q], dim=-1)


def prior_samples(order=None):
    if order is None:
        axes = 2 * torch.eye(4)
        return correlate_effects(torch.cat([axes, -axes]), True), torch.full((8,), 1/8)
    a, w = np.polynomial.hermite_e.hermegauss(order)
    z = torch.tensor(a, dtype=torch.float32)
    p = torch.tensor(w / w.sum(), dtype=torch.float32)
    return correlate_effects(torch.cartesian_prod(z, z, z, z), True), torch.cartesian_prod(p, p, p, p).prod(1)


def prior_point(concentration, weights, inference=False):
    """各节点已叠加全部给药段。八点训练权重本身归一化。"""
    w = weights.double()
    if inference:
        w = w / w.sum()
    return (concentration.log() @ w).exp()


def reparameterize(mu, log_var, n_samples):
    eps = torch.randn(len(mu), n_samples // 2, mu.shape[-1])
    return mu[:, None] + (0.5 * log_var[:, None]).exp() * torch.cat([eps, -eps], dim=1)


def kl_divergence_standard_normal(mu, log_var):
    return 0.5 * (mu.square() + log_var.exp() - 1 - log_var).sum(-1)


class NeuroPK_Phase2(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = FTDispositionEncoder(len(features))
        self.ode_solver = DifferentiableTwoCompSolver()
        self.log_noise = nn.Parameter(torch.tensor(_MODEL["noise"]).log())
        variances = [sum(_cfg["cl_variances"]), *_MODEL["distribution_variances"]]
        self.register_buffer("omega", torch.tensor(variances).sqrt())

    def forward(self, inputs, z, regularize=False):
        x_static, clinical, segments, index, tad = inputs
        location, rates = self.net(x_static, clinical, segments)
        params = location[:, None] + self.omega * z
        pred = self.ode_solver(params, segments, index, tad, rates)
        if not regularize:
            return pred
        offsets = location - self.net.typical(clinical)
        centered = offsets - offsets.mean(0)
        penalty = 0.5 * (centered / self.omega).square().sum(1).mean()
        width = self.ode_solver.knots.diff()
        roughness = (rates.double().diff(dim=1).square()/width).sum(1).mean()
        return pred, penalty + _MODEL["roughness_hours"]*roughness
