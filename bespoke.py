"""Small-scale RK2–Bespoke reproduction. Shaul et al., arXiv:2310.19075,
Eqs. 19–21, 25–26, 28, Lemma D.3, Appendix F. Solver fitting needs no test images.
"""
import numpy as np
import torch
from scipy.integrate import solve_ivp
from torch import nn


class ScaleTime(nn.Module):
    """Use 2n positive gaps (one normalization redundancy), 8n−1 free scalars."""
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.gap = nn.Parameter(torch.ones(2*n))
        self.rate = nn.Parameter(torch.ones(2*n))
        self.log_s = nn.Parameter(torch.zeros(2*n))
        self.ds = nn.Parameter(torch.zeros(2*n))

    def grid(self):
        g = self.gap.abs().clamp_min(1e-7).cumsum(0)
        t = torch.cat([g.new_zeros(1), g/g[-1]])
        s = torch.cat([g.new_ones(1), self.log_s.exp()])
        return t, self.rate.abs().clamp_min(1e-7), s, self.ds

    def step(self, net, x, i, grid):
        t, dt, s, ds = grid
        h, j = 1/self.n, 2*i
        z = (s[j]+h/2*ds[j])*x + h/2*s[j]*dt[j]*net(x,t[j])
        b = j+1
        v = ds[b]/s[b]*z + dt[b]*s[b]*net(z/s[b],t[b])
        return (s[j]*x+h*v)/s[j+2]

    def forward(self, net, x):
        grid = self.grid()
        for i in range(self.n):
            x = self.step(net,x,i,grid)
        return x

    def local_loss(self, net, path):
        grid = self.grid()
        t, dt, s, ds = grid
        h = 1/self.n
        # Paper's proxy with L_tau=1, not a certified bound on this U-Net.
        lip = ds.abs()/s[:-1]+dt
        L = s[:-1:2]/s[2::2]*(1+h*lip[1::2]*(1+h/2*lip[::2]))
        # Algorithm 2. Recursion gives d_n + L_(n-1) d_(n-1) + ...
        total = 0.
        start = path[0]
        for i in range(self.n):
            end = auxiliary(net,path,t[2*i+2]) if i+1<self.n else path[-1]
            pred = self.step(net,start,i,grid)
            total = (pred-end).norm(dim=-1).mean() + L[i]*total
            start = end
        return total


@torch.no_grad()
def dopri_path(net, x, intervals=128):
    """Dormand–Prince 5(4), then interpolate the stored uniform knots in auxiliary."""
    def fun(t, y):
        return net(torch.from_numpy(y).float().view_as(x),float(t)).numpy().ravel()
    r = solve_ivp(fun, (0,1), x.numpy().ravel(), method='RK45', rtol=1e-5, atol=1e-6,
                  t_eval=np.linspace(0,1,intervals+1))
    if not r.success:
        raise RuntimeError(r.message)
    return torch.from_numpy(r.y.T.copy()).float().reshape(-1,*x.shape)


def auxiliary(net, path, t):
    with torch.no_grad():
        u = t.detach()*(len(path)-1)
        i = min(int(u),len(path)-2)
        value = path[i].lerp(path[i+1],u-i)
        v = net(value,t.detach())
    return value + v*(t-t.detach())


def fit(net, n, path, target=None, checkpoints=(40,120), lr=.002):
    """Matching endpoint objective is an extra control, not the paper loss."""
    model = ScaleTime(n)
    opt = torch.optim.Adam(model.parameters(),lr=lr)
    saved, trace, best = {}, [], float('inf')
    for k in range(1,max(checkpoints)+1):
        opt.zero_grad(set_to_none=True)
        loss = (model(net,path[0])-target).square().mean() if target is not None else model.local_loss(net,path)
        if not torch.isfinite(loss):
            raise ArithmeticError('Nonfinite calibration loss')
        trace.append(loss.item())
        if trace[-1] < best:
            best = trace[-1]
            weights = {k:v.detach().clone() for k,v in model.state_dict().items()}
        if k in checkpoints:
            saved[k] = ScaleTime(n).eval().requires_grad_(False)
            saved[k].load_state_dict(weights)
        loss.backward()
        opt.step()
    return saved, trace
