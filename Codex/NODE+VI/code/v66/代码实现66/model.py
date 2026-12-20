"""神经参数化二室 ODE 与 log PK 随机效应。"""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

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


class ResidualCalibrator:
    """按指定查询时间选择训练好的残差模型。"""
    def __init__(self):
        options = _cfg["residual"].copy()
        self.boundary = options.pop("boundary")
        self.offset = options.pop("offset")
        self.models = [HistGradientBoostingRegressor(
            loss="absolute_error", random_state=_cfg["SEED"], early_stopping=False, **options
        ) for _ in range(10)]

        self.window = HistGradientBoostingRegressor(
            loss="gamma", random_state=_cfg["SEED"], early_stopping=False,
            **{**options, "max_leaf_nodes": _cfg["window"]["max_leaf_nodes"]})

    @staticmethod
    def window_scale(x):
        cl, v1 = _MODEL["pk_init"][:2]
        if not x.Gender.isin([1, 2]).all():
            raise ValueError("未知性别编码")
        den = np.where(x.Gender == 1, 6680+216*x.BMI, 8780+244*x.BMI)
        size = (9270*x.BW/den/_cfg["window"]["reference_ffm"]).to_numpy()
        return x.AMT_TOTAL.to_numpy()/(1000*size) * np.exp(-(cl/v1)*(x.TAD.to_numpy()-10))

    def radius(self, z, own=None):
        dist = np.minimum.reduceat(cdist(z, self.support), self.starts, axis=1)
        if own is not None:
            dist[np.arange(len(z)), own] = np.inf
        k = _cfg["window"]["neighbors"]-1
        return np.partition(dist, k, axis=1)[:, k]

    def fit_support(self, x, patients):
        cfg = _cfg["window"]
        self.scaler = StandardScaler()
        z = self.scaler.fit_transform(x[cfg["support"]])
        _, own, count = np.unique(patients, return_inverse=True, return_counts=True)
        if len(count) <= cfg["neighbors"]:
            raise ValueError("训练患者数不足")
        self.support = z[np.argsort(own, kind="stable")]
        self.starts = count.cumsum()-count
        self.lo, self.hi = np.quantile(self.radius(z, own), cfg["quantiles"])
        if not self.hi > self.lo:
            raise ValueError("邻域尺度退化")

    @staticmethod
    def dose_features(rows):
        return rows.assign(rel_exposure=rows.dose_ratio*rows.cr_ratio**.49,
                           dose_renal=rows.AMT_TOTAL/rows.CLCR,
                           rate_renal=rows.rate/rows.CLCR,
                           past_dose=rows.effort/np.maximum(rows.course-1, 1))

    def predict_window(self, x, reference):
        rows = x[_cfg["window"]["columns"]]
        scale = self.window_scale(x)
        prior = np.exp(rows.log_pk.to_numpy())
        mean = np.mean([(scale*a.predict(rows) + prior*b.predict(rows))/2
                        for a, b in self.members], axis=0)
        center = self.level * scale
        radius = abs(np.log(reference/center))
        value = np.log(mean/center) + _cfg["window"]["log_shift"]
        mean = center * np.exp(np.clip(value, -radius, radius))
        third = x.three.to_numpy()*self.third.predict(self.dose_features(rows))
        start, end = _cfg["window"]["ensemble_share"]
        r = np.clip((x.dose_time.to_numpy()-_cfg["window"]["dose_center"])/3 + .5, 0, 1)
        share = start + (end-start)*r
        proposal = (share*mean**3 + (1-share)*third**3)**(1./3)
        error = abs(np.log(reference)-rows.log_pk.to_numpy())
        d = error/np.maximum(x.spread.to_numpy()*_cfg["window"]["width"], 1e-12)
        z = self.scaler.transform(x[_cfg["window"]["support"]])
        weight = np.clip((self.hi-self.radius(z))/(self.hi-self.lo), 0, 1)
        weight *= np.exp(-.5*d*d)
        delta = proposal - reference
        left, right = _cfg["window"]["down_weight"]
        ramp = np.clip((x.TAD.to_numpy()-_cfg["window"]["transition"])/3 + .5, 0, 1)
        factor = left + ramp*(right-left)
        update = np.where(delta < 0, factor*delta, delta)
        return reference + weight*update

    @staticmethod
    def weights(keys, power):
        freq = keys.groupby(keys).transform("size").to_numpy()
        weight = freq ** (-float(power))
        return weight

    def fit(self, x, residual, patients, courses, target):
        alt = x.alt.to_numpy()
        three = x.three.to_numpy()
        history = x.drop(columns=["alt", "three", "spread"])
        x = history.drop(columns=_cfg["history"][0])
        early = x.TAD.to_numpy() <= self.boundary
        power = _cfg["frequency_power"]
        weights = [None, self.weights(patients, power)[early],
                   self.weights(patients[early], power), self.weights(courses, 1)[~early]]
        for model, mask, weight in zip(self.models, (early, early, early, ~early), weights):
            if weight is not None:
                weight = weight / weight.mean()
            model.fit(x.loc[mask], residual[mask].clip(-3, 3), sample_weight=weight)
        z = x.loc[early].assign(log_pk=np.log(alt[early]))
        y = np.log(target[early]/alt[early]).clip(-3, 3)
        for model, weight in zip(self.models[4:7], weights[:3]):
            w = None if weight is None else weight/weight.mean()
            model.fit(z, y, sample_weight=w)
        for model, weight in zip(self.models[7:], weights[:3]):
            w = None if weight is None else weight/weight.mean()
            model.fit(history.loc[early], residual[early].clip(-3, 3), sample_weight=w)
        cfg = _cfg["window"]
        mask = history.TAD.between(*cfg["training_hours"]).to_numpy()
        rows = history.loc[mask, cfg["columns"]]
        ids = patients.to_numpy()[mask]
        self.fit_support(rows, ids)
        keys = np.unique(ids)
        rng = np.random.default_rng(_cfg["SEED"])
        scales = (self.window_scale(history.loc[mask]), np.exp(rows.log_pk.to_numpy()))
        self.third = clone(self.window).fit(self.dose_features(rows), target[mask]/three[mask],
                                            sample_weight=np.ones(len(rows)))
        self.level = np.median(target[mask]/scales[0])
        self.members = []
        for _ in range(cfg["draws"]):
            keep = np.isin(ids, rng.choice(keys, int(len(keys)*cfg["fraction"]), replace=False))
            self.members.append(tuple(
                clone(self.window).fit(rows.loc[keep], (target[mask]/s)[keep],
                                       sample_weight=np.ones(keep.sum())) for s in scales))
        z = x.loc[~early]
        self.actions = np.exp(np.linspace(-7., 3., 201))
        self.times = np.log(z.TAD.to_numpy())
        ratio = self.actions[None, :] / target[~early, None]
        self.risk = abs(ratio-1) - _cfg["tail"]["reward"]*((ratio > .5) & (ratio < 2))
        return self

    def tail_action(self, t):
        distance = (np.log(t[:, None])-self.times)/_cfg["tail"]["width"]
        kernel = -.5*distance**2
        weights = np.exp(kernel-kernel.max(axis=1, keepdims=True))
        return self.actions[(weights @ self.risk).argmin(axis=1)]

    def predict_peak(self, x, start=4):
        u, a, b = [np.exp(m.predict(x) + self.offset[0]) for m in self.models[start:start+3]]
        gate = np.clip((x.TAD.to_numpy() - 4) / 3, 0, 1)
        return (1-gate)*u + gate*(a+b)/2

    def predict(self, x):
        t = x.TAD.to_numpy()
        early = t <= self.boundary
        result = np.empty(len(x))
        if early.any():
            result[early] = self.predict_peak(x.loc[early], start=0)
        if (~early).any():
            result[~early] = np.exp(self.models[3].predict(x.loc[~early]) + self.offset[1])
        return result
