"""神经参数化二室 ODE 与 log PK 随机效应。"""
import numpy as np
import torch
from torch import nn

from data_process import _cfg, features

_MODEL = _cfg["model"]


class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, token_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, token_dim) * 0.1)
        self.bias = nn.Parameter(torch.randn(num_features, token_dim) * 0.2)

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight + self.bias


class FTTransformerStaticEncoder(nn.Module):
    def __init__(self, num_features, token_dim):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, token_dim)
        self.cls = nn.Parameter(torch.randn(1, 1, token_dim) * 0.1)
        layer = nn.TransformerEncoderLayer(token_dim, _MODEL["n_heads"], 2 * token_dim,
                                           _MODEL["dropout"], batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, _MODEL["n_layers"],
                                                  norm=nn.LayerNorm(token_dim),
                                                  enable_nested_tensor=False)

    def forward(self, x):
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), self.tokenizer(x)], dim=1)
        return self.transformer(tokens)[:, 0]


class FTDispositionEncoder(nn.Module):
    def __init__(self, static_dim):
        super().__init__()
        d = _MODEL["token_dim"]
        self.static_encoder = FTTransformerStaticEncoder(static_dim, d)
        self.head = nn.Linear(static_dim + d, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("baseline", torch.tensor(_MODEL["pk_init"]).log())

    def typical(self, clinical):
        _, _, age, bsa, cr, sex = clinical.unbind(-1)
        offset = self.baseline.expand(len(age), -1).clone()
        offset[:, 0] += (-0.49 * (cr / (88.4*0.74)).log() - 0.18 * (age / 58).log()
                         + 0.23 * (bsa / 1.73).log() + torch.log1p(-0.16 * (sex == 2)))
        offset[:, 1:] += (bsa / 1.97).log()[:, None]
        return offset

    def forward(self, x_static, clinical):
        combined = torch.cat([x_static, self.static_encoder(x_static)], dim=1)
        return self.typical(clinical) + self.head(combined)


class DifferentiableTwoCompSolver(nn.Module):
    def forward(self, params, segments, index, tad):
        """params [疗程,样本,4]，segments [疗程,段,3]，返回 [观测,样本]。"""
        cl, v1, v2, q = params.exp().unbind(-1)
        k10, k12, k21 = cl / v1, q / v1, q / v2
        total = k10 + k12 + k21
        alpha = (total + (total.square() - 4 * k10 * k21).sqrt()) / 2
        beta = k10 * k21 / alpha
        weight = (alpha - k21) / (alpha - beta)
        amt, duration, lag = segments[:, None].unbind(-1)

        def component(rate):
            rd = rate.unsqueeze(-1) * duration.clamp_min(1e-8)
            end = (amt * (-torch.expm1(-rd) / rd) * torch.exp(-rate.unsqueeze(-1) * lag)).sum(-1)
            return end[index] * torch.exp(-rate[index] * tad[:, None])

        return (weight[index] * component(alpha) + (1 - weight[index]) * component(beta)) / v1[index]


def prior_samples(order=None):
    if order is None:
        axes = 2 * torch.eye(4)
        return torch.cat([axes, -axes]), torch.full((8,), 1/8)
    a, w = np.polynomial.hermite_e.hermegauss(order)
    z = torch.tensor(a, dtype=torch.float32)
    p = torch.tensor(w / w.sum(), dtype=torch.float32)
    return torch.cartesian_prod(z, z, z, z), torch.cartesian_prod(p, p, p, p).prod(1)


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
        self.register_buffer("correction", torch.zeros(2*(1+len(_cfg["decay"]["hours"])), dtype=torch.float64))

    def forward(self, inputs, z, regularize=False):
        x_static, clinical, segments, index, tad = inputs
        location = self.net(x_static, clinical)
        params = location[:, None] + self.omega * z
        pred = self.ode_solver(params, segments, index, tad).clamp_min(1e-12)
        if not regularize:
            return pred
        offsets = location - self.net.typical(clinical)
        centered = offsets - offsets.mean(0)
        penalty = 0.5 * (centered / self.omega).square().sum(1).mean()
        return pred, penalty
