"""神经参数化二室 ODE 与 log PK 随机效应。"""
import numpy as np
import torch
from torch import nn

from data_process import ARM, PROFILE, _cfg, features, HERE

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

        if ARM == "A":
            self.gamma = nn.Parameter(torch.zeros(()))

    def typical(self, clinical):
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
        gated = e * (2*self.gate(shape).sigmoid())
        velocity = self.velocity(gated).tanh().exp()
        rates = torch.cat([torch.ones_like(velocity[:, :1]), velocity], 1)
        residual = self.head(e)
        if ARM == "A":
            z = (clinical[:, 1]/1.97).log()
            v1 = self.head.bias[1] + self.gamma*z
            residual = torch.cat([residual[:, :1], v1[:, None], residual[:, 2:]], 1)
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
        return area.sum(1) + elapsed[:, -1]*r[:, -1]

    def forward(self, params, segments, index, tad, rates):
        if ARM != "B":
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
            if ARM == "B":
                return end
            return end[index] * torch.exp(-rate[index] * tau[:, None])

        if ARM == "B":
            first, second = component(alpha), component(beta)
            a1 = weight*first + (1-weight)*second
            a2 = k12*(second-first)/(alpha-beta)
            inputs = torch.stack([a1,a2,k10,k12,k21],-1)[index]
            return EliminationFlow.apply(inputs, rates.double()[index], tad, self.knots)/v1[index]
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
# C++ 只计算既定速率下的停滴后状态、数值审计量和中央室输出的一阶导数。
# 由 python model.py 单独编译，运行时不启动编译器。
_SOURCE = r"""
#include <algorithm>
#include <cmath>
#include <vector>
constexpr int K=24;
struct Step {
    double a[K+1], b[K+1], h, ra, dr, f, df;
    int j;
};
extern "C" int solve(int n,int samples,int knots,int refine,const double* x,const double* r,
                     const double* t,const double* nodes,double* out,double* diff,double* aux) {
    std::vector<Step> tape;
    tape.reserve(64);
    for (int i=0;i<n;i++) {
        const double* rate=r+i*knots;
        for(int m=0;m<samples;m++) {
            int row=i*samples+m;
            const double* w=x+row*5;
            double a=w[0],b=w[1], k=w[2],u=w[3],v=w[4],elim=0;
            double low=std::min(a,b);
            tape.clear();
            Step single;
            for(int j=0;j<knots && nodes[j]<t[i];j++) {
                bool last=(j==knots-1);
                double full=last ? t[i]-nodes[j] : nodes[j+1]-nodes[j];
                double len=std::min(full,t[i]-nodes[j]);
                double slope=last ? 0 : rate[j+1]-rate[j];
                double delta=slope*len/full;
                double bound=len*(k*(rate[j]+std::max(0.,delta))+2*(u+v));
                if(!std::isfinite(bound)||bound>2.5e4) return 1;
                int count=refine*std::max(1,(int)std::ceil(std::max(bound/2.5,
                                std::sqrt(len*k*std::abs(delta)/.16))));
                double h=len/count, df=last ? 0 : h/full;
                for(int l=0;l<count;l++) {
                    Step& s=diff ? tape.emplace_back() : single;
                    s.h=h; s.f=l*df; s.df=df; s.j=j;
                    s.ra=rate[j]+s.f*slope; s.dr=slope*df;
                    s.a[0]=a; s.b[0]=b;
                    double pa=0., hk=h*k*s.ra, hn=h*k*s.dr, hu=h*u, hv=h*v;
                    for(int d=0;d<K;d++) {
                        double ca=s.a[d], cb=s.b[d], flow=hu*ca-hv*cb;
                        double na=(-hk*ca-hn*pa-flow)/(d+1), nb=flow/(d+1);
                        s.a[d+1]=na; s.b[d+1]=nb;
                        a+=na; b+=nb; pa=ca;
                    }
                    if(aux) for(int d=0;d<=K;d++)
                        elim+=h*k*s.a[d]*(s.ra/(d+1)+s.dr/(d+2));
                    low=std::min(low,std::min(a,b));
                    if(!std::isfinite(a+b) || low < -1.e-10) return 2;
                }
            }
            out[row]=a;
            if(aux) {aux[3*row]=b;aux[3*row+1]=elim;aux[3*row+2]=low;}
            if(!diff) continue;
            double *g=diff+row*(5+knots);
            double ga=1.,gb=0.;
            for(auto it=tape.rbegin();it!=tape.rend();++it) {
                const Step& s=*it;
                double da=ga,db=gb,carry=0.,gra=0.,gdr=0.;
                for(int d=K-1;d>=0;d--) {
                    double ca=s.a[d],cb=s.b[d],pa=d ? s.a[d-1] : 0.;
                    double p=s.h*da/(d+1), q=s.h*(db-da)/(d+1);
                    g[2]-=p*(s.ra*ca+s.dr*pa);
                    g[3]+=q*ca;g[4]-=q*cb;
                    gra-=p*k*ca;gdr-=p*k*pa;
                    da=ga+carry-p*k*s.ra+q*u;
                    db=gb-q*v;
                    carry=-p*k*s.dr;
                }
                ga=da;gb=db;
                g[5+s.j]+=gra*(1-s.f)-gdr*s.df;
                if(s.j+1<knots)g[6+s.j]+=gra*s.f+gdr*s.df;
            }
            g[0]=ga;g[1]=gb;
        }
    }
    return 0;
}
"""
LIBRARY = HERE.parents[2] / "other/v116/runtime/flow.so"
_kernel = None


def load_kernel():
    import ctypes as c
    global _kernel
    lib = c.CDLL(str(LIBRARY))
    _kernel = lib.solve
    _kernel.argtypes = [c.c_int]*4+[c.c_void_p]*7
    _kernel.restype = c.c_int


def propagate(x, rates, t, nodes, refine=1, grad=False, audit=False):
    if _kernel is None:
        load_kernel()
    x, rates, t, nodes = [a.contiguous() for a in (x,rates,t,nodes)]
    n,s,d = x.shape
    m = nodes.numel()
    if not (d==5 and rates.shape==(n,m) and t.shape==(n,) and nodes.shape==(m,)
            and all(a.dtype==torch.float64 and a.device.type=="cpu" for a in (x,rates,t,nodes))):
        raise ValueError("B 的求解器要求双精度 CPU 和匹配的张量")
    y = x.new_empty((n,s))
    jac = x.new_zeros((n,s,5+m)) if grad else None
    aux = x.new_empty((n,s,3)) if audit else None
    args = [a.data_ptr() if a is not None else None for a in (x,rates,t,nodes,y,jac,aux)]
    status = _kernel(n,s,m,refine,*args)
    if status:
        raise FloatingPointError(f"B 的速率或非负性检查失败 {status}")
    return y,jac,aux


class EliminationFlow(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,rates,t,nodes):
        y,jac,_ = propagate(x,rates,t,nodes,grad=any(ctx.needs_input_grad[:2]))
        if jac is not None:
            ctx.save_for_backward(jac)
        return y

    @staticmethod
    def backward(ctx, grad):
        jac, = ctx.saved_tensors
        total = jac*grad.unsqueeze(-1)
        return total[..., :5],total[..., 5:].sum(1),None,None


if __name__=="__main__":
    import subprocess
    LIBRARY.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["g++","-std=c++17","-O3","-fno-math-errno","-ffp-contract=off",
                    "-fPIC","-shared","-x","c++","-","-o",str(LIBRARY)],input=_SOURCE,
                   check=True,text=True)
