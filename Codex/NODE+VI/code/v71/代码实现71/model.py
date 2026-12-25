"""神经参数化三室 ODE 与 log PK 随机效应。"""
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

    def forward(self, x_static, clinical):
        combined = torch.cat([x_static, self.static_encoder(x_static)], dim=1)
        crcl, alb, age = clinical.unbind(-1)
        offset = self.baseline.expand(len(age), -1).clone()
        offset[:, 0] += (0.49 * (crcl / 98).log() + 0.35 * (alb / 40).log()
                         + (age > 60) * clinical.new_tensor(0.89).log())
        return offset + self.head(combined)


class DifferentiableThreeCompSolver(nn.Module):
    def forward(self, params, segments, index, tad):
        """在对称坐标下分解中央室单位脉冲响应。"""
        cl, v1, v2, q = params.double().exp().unbind(-1)
        v3, q3 = _MODEL["peripheral"]
        k2 = -q / (v1*v2).sqrt()
        k3 = -q3 / (v1*v3).sqrt()
        zero = torch.zeros_like(k2)
        rates = torch.stack([(cl+q+q3)/v1, k2, k3, k2, q/v2, zero,
                             k3, zero, zero+q3/v3], -1).reshape(*cl.shape, 3, 3)
        rate, vec = torch.linalg.eigh(rates)
        w = vec[..., 0, :].square() / v1[..., None]
        amt, duration, lag = segments.double()[:, None, None].unbind(-1)
        rd = rate[..., None] * duration.clamp_min(1e-8)
        end = (amt * (-torch.expm1(-rd)/rd) * torch.exp(-rate[..., None]*lag)).sum(-1)
        decay = torch.exp(-rate[index] * tad[:, None, None])
        return ((w * end)[index]*decay).sum(-1).to(params.dtype)


def correlate_effects(z, marginal):
    between, within = _cfg["cl_variances"]
    variance = between + within if marginal else between
    r = _cfg["cl_vc_covariance"] / (variance * _cfg["vc_variance"])**0.5
    if abs(r) >= 1:
        raise ValueError("协方差矩阵必须正定")
    vc = r * z[..., :1] + (1 - r*r)**0.5 * z[..., 1:2]
    return torch.cat([z[..., :1], vc, z[..., 2:]], dim=-1)


def prior_samples(n_samples):
    generator = torch.Generator().manual_seed(_cfg["SEED"])
    eps = torch.randn(1, n_samples // 2, 4, generator=generator)
    return correlate_effects(torch.cat([eps, -eps], dim=1), marginal=True)


def reparameterize(mu, log_var, n_samples):
    eps = torch.randn(len(mu), n_samples // 2, mu.shape[-1])
    return mu[:, None] + (0.5 * log_var[:, None]).exp() * torch.cat([eps, -eps], dim=1)


def kl_divergence_standard_normal(mu, log_var):
    return 0.5 * (mu.square() + log_var.exp() - 1 - log_var).sum(-1)


class NeuroPK_Phase2(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = FTDispositionEncoder(len(features))
        self.ode_solver = DifferentiableThreeCompSolver()
        self.log_noise = nn.Parameter(torch.tensor(_MODEL["noise"]).log())
        self.register_buffer("omega", torch.tensor(_MODEL["omega"]))

    def forward(self, inputs, z):
        x_static, clinical, segments, index, tad = inputs
        params = self.net(x_static, clinical)[:, None] + self.omega * z
        return self.ode_solver(params, segments, index, tad).clamp_min(1e-12)
