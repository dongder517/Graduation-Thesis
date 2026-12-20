"""神经参数化二室 ODE 与 log PK 随机效应。"""
import numpy as np
import torch
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

from data_process import _cfg, features, time_features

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


class FTGatedHybridEncoder(nn.Module):
    def __init__(self, static_dim, dynamic_dim):
        super().__init__()
        d = _MODEL["token_dim"]
        self.static_encoder = FTTransformerStaticEncoder(static_dim, d)
        self.gating_net = nn.Sequential(nn.Linear(dynamic_dim, d), nn.Sigmoid())
        self.head = nn.Linear(static_dim + dynamic_dim + d, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("baseline", torch.tensor(_MODEL["pk_init"]).log())

    def forward(self, x_static, x_dynamic, clinical):
        gated = self.static_encoder(x_static) * self.gating_net(x_dynamic)
        combined = torch.cat([x_static, x_dynamic, gated], dim=1)
        crcl, alb, age = clinical.unbind(-1)
        offset = self.baseline.expand(len(age), -1).clone()
        offset[:, 0] += (0.49 * (crcl / 98).log() + 0.35 * (alb / 40).log()
                         + (age > 60) * clinical.new_tensor(0.89).log())
        return offset + self.head(combined)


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
        self.net = FTGatedHybridEncoder(len(features), len(time_features))
        self.ode_solver = DifferentiableTwoCompSolver()
        self.register_buffer("omega", torch.tensor(_MODEL["omega"]))
        self.register_buffer("early", torch.zeros(len(features) + len(time_features) + 3))
        self.register_buffer("calibration", torch.zeros(len(_cfg["calibration"]["hours"])))

    def forward(self, inputs, z):
        x_static, x_dynamic, clinical, segments, index, tad = inputs
        params = self.net(x_static, x_dynamic, clinical)[:, None] + self.omega * z
        return self.ode_solver(params, segments, index, tad).clamp_min(1e-12)


class TimeKernel:
    def __init__(self):
        self.cfg = _cfg["kernel"]
        self.scaler = StandardScaler()

    def design(self, x, fit=False):
        z = x[self.cfg["cols"]].astype(float).copy()
        for key in z:
            if key not in ("Age", "Gender", "fraction", "hour"):
                z[key] = np.log(z[key].clip(lower=.01))
        z["deviation"] = x.log_pk - np.log(x.AMT_TOTAL/30) + .25*(x.TAD+x.duration_TOTAL*.5)
        z["time"] = x.TAD
        if fit:
            self.scaler.fit(z)
        a = self.scaler.transform(z).clip(-3, 3)
        return np.column_stack([a, a*((x.TAD.to_numpy()[:, None]-10)/7)])

    def fit(self, x, residual):
        use = x.TAD.between(3, 19).to_numpy()
        design = self.design(x.loc[use], fit=True)
        self.regressor = KernelRidge(kernel="rbf", alpha=self.cfg["alpha"],
                                     gamma=self.cfg["bandwidth"]/design.shape[1])
        self.regressor.fit(design, residual[use].clip(-1.5, 1.5))
        return self

    def predict(self, x):
        return np.exp(self.regressor.predict(self.design(x)) + self.cfg["offset"])


class ResidualCalibrator:
    """按指定查询时间选择训练好的残差模型。"""
    def __init__(self):
        options = _cfg["residual"].copy()
        self.boundary = options.pop("boundary")
        self.offset = options.pop("offset")
        self.models = [HistGradientBoostingRegressor(
            loss="absolute_error", random_state=_cfg["SEED"], early_stopping=False, **options
        ) for _ in range(13)]

    @staticmethod
    def weights(keys, power):
        freq = keys.groupby(keys).transform("size").to_numpy()
        weight = freq ** (-float(power))
        return weight

    def fit(self, x, residual, patients, courses):
        early = x.TAD.to_numpy() <= self.boundary
        power = _cfg["frequency_power"]
        weights = [None, self.weights(patients, power)[early], self.weights(patients[early], power)]
        features = x.drop(columns=["pk_gfr", "sd", "sd_gfr"])
        z = features.loc[early]
        alt = np.log(x.pk_gfr.to_numpy()[early])
        for j, design in enumerate((z, z.assign(log_pk=alt))):
            target = residual[early]
            if j:
                target = target + z.log_pk.to_numpy() - alt
            sd = x[("sd", "sd_gfr")[j]].to_numpy()[early]
            for k, labels in enumerate((target.clip(-3, 3), target.clip(-3, 3)/sd)):
                start = 6*j + 3*k
                for model, w in zip(self.models[start:start+3], weights):
                    model.fit(design, labels, sample_weight=None if w is None else w / w.mean())
        w = self.weights(courses, 1)[~early]
        self.models[-1].fit(features.loc[~early], residual[~early].clip(-3, 3), sample_weight=w/w.mean())
        self.kernel = TimeKernel().fit(features, residual)
        opts = _cfg["quantile"].copy()
        self.mix = opts.pop("weight")
        loss = f"Quantile:alpha={opts.pop('alpha')}"
        late = features.loc[~early]
        r = residual[~early]
        self.quantiles = [CatBoostRegressor(
            loss_function=loss, random_seed=_cfg["SEED"], thread_count=1,
            allow_writing_files=False, verbose=False, **opts).fit(late, target)
            for target in (r, r + late.log_pk.to_numpy())]
        return self

    def adjust_late(self, x, out):
        t = x.TAD.to_numpy()
        weight = self.mix * np.clip((t-21)/6, 0, 1) * (1-np.clip((t-84)/24, 0, 1))
        mask = weight > 0
        if mask.any():
            late = x.loc[mask].drop(columns=["pk_gfr", "sd", "sd_gfr"])
            r, d = [m.predict(late, thread_count=1) for m in self.quantiles]
            mix = np.clip((54-t[mask])/6, 0, 1)
            log_value = mix * (r + late.log_pk.to_numpy()) + (1-mix) * d
            out[mask] *= np.exp(weight[mask] * (log_value - np.log(out[mask])))
        return out

    def predict(self, x):
        t = x.TAD.to_numpy()
        early = t <= self.boundary
        result = np.empty(len(x))
        features = x.drop(columns=["pk_gfr", "sd", "sd_gfr"])
        if early.any():
            z = features.loc[early]
            alt = np.log(x.pk_gfr.to_numpy()[early])
            gate = np.clip((t[early] - 4) / 3, 0, 1)
            blend = np.clip((t[early] - 6) / 2, 0, 1)

            def correction(models, design, scale):
                u, a, b = [np.exp(m.predict(design) * scale + self.offset[0]) for m in models]
                return (1 - gate) * u + gate * (a + b) / 2

            def branch(models, design, sd):
                ordinary = correction(models[:3], design, 1.)
                scaled = correction(models[3:], design, sd)
                return ordinary + blend * (scaled - ordinary)

            first = branch(self.models[:6], z, x.sd.to_numpy()[early])
            second = branch(self.models[6:12], z.assign(log_pk=alt), x.sd_gfr.to_numpy()[early])
            result[early] = (first + second * np.exp(alt - z.log_pk.to_numpy())) / 2
        if (~early).any():
            result[~early] = np.exp(self.models[-1].predict(features.loc[~early]) + self.offset[1])
        return result
