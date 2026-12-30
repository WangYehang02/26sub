"""Reproduction adapters for GAD-NR via PyGOD and VGOD via PyG. See METHODS.md."""

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GIN, GAT
from torch_geometric.utils import negative_sampling, add_self_loops, to_undirected, coalesce
from pygod.nn.gadnr import GADNRBase
import random


def setrng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_graph(x, e, device):
    n = len(x)
    edge = torch.from_numpy(np.ascontiguousarray(e, dtype=np.int64))
    edge = coalesce(edge[:, edge[0] != edge[1]], num_nodes=n)
    raw = torch.from_numpy(np.ascontiguousarray(x, np.float32))
    return raw.to(device), edge.to(device)


class RankOneNR(GADNRBase):
    def full_batch_neigh_recon(self, h1, h0, edge_index):
        # Follow PyGOD full_batch_neigh_recon. I + vv^T is never materialized.
        if self._target is None:
            with torch.no_grad():
                self._target = (self.mean_agg(h0, edge_index), self.std_agg(h0, edge_index))
        tgt, u = self._target
        batch = h1.unsqueeze(0).repeat(self.sample_size, 1, 1)
        noise = self.m_fullbatch.sample().to(self.device)
        gen = self.mlp_gen(self.mlp_mean(batch) + self.mlp_sigma(batch).exp() * noise)
        d = h1.shape[1]
        v = gen.std(0) / (self.sample_size**0.5)
        diff = gen.mean(0) - tgt
        dot = lambda x, y: (x * y).sum(1)
        uu = dot(u, u)
        vv = dot(v, v)
        tr = d + uu - (vv + dot(u, v) ** 2) / (1 + vv)
        maha = dot(diff, diff) - dot(diff, v) ** 2 / (1 + vv)
        return [1 + uu, 1 + vv, d, tr[:, None, None], maha]

    def forward(self, *args, **kwargs):
        self._target = None
        return super().forward(*args, **kwargs)


def params(g, x, deg):
    return dict(
        in_dim=x.shape[1],
        hid_dim=128 if g in ("cora", "inj_cora") else 16,
        encoder_layers=1,
        deg_dec_layers=4,
        fea_dec_layers=3,
        sample_size=2,
        sample_time=3,
        neighbor_num_list=deg,
        neigh_loss="KL",
        lambda_loss1=0.001,
        lambda_loss2=0.8,
        lambda_loss3=0.5,
        full_batch=True,
        device=x.device,
    )


def nr_input(x, e):
    x = F.normalize(x, p=1, dim=1)
    edge = add_self_loops(to_undirected(e, num_nodes=len(x)), num_nodes=len(x))[0]
    deg = torch.bincount(edge[1], minlength=len(x))
    return x, edge, deg


def gadnr(x, e, seed, g):
    setrng(seed)
    x, e, deg = nr_input(x, e)
    net = RankOneNR(**params(g, x, deg.cpu())).to(x.device).train()
    degpars = list(net.degree_decoder.parameters())
    did = set(map(id, degpars))
    opt = torch.optim.Adam(
        [
            dict(params=[p for p in net.parameters() if id(p) not in did]),
            dict(params=degpars, lr=0.01),
        ],
        lr=0.01,
        weight_decay=0.0003,
    )
    for t in range(100):
        pred = net(x, e)
        loss, score, *_ = net.loss_func(*pred, deg)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return score.detach().flatten().cpu().numpy()


def aggregation(edge, x):
    n = len(x)
    src, dst = edge
    deg = torch.bincount(dst, minlength=n)
    A = (
        torch.sparse_coo_tensor(edge.flip(0), torch.ones_like(src, dtype=x.dtype), (n, n))
        .coalesce()
        .to_sparse_csr()
    )
    h = A @ x
    return h / deg.clamp(min=1)[:, None], deg


class Variance(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, 128)

    def forward(self, x, e):
        y = F.normalize(self.proj(x), dim=1)
        mean, deg = aggregation(e, y)
        # E||Z-mean||² = E||Z||² - ||mean||². Unit vector norms are retained explicitly.
        second, _ = aggregation(e, y.square().sum(1, keepdim=True))
        return second[:, 0] - mean.square().sum(1)


class Recon(nn.Module):
    def __init__(self, d, weibo):
        super().__init__()
        self.enc = nn.Linear(d, 128)
        self.gnn = (GAT if weibo else GIN)(128, 128, 2)
        self.dec = nn.Linear(128, d)

    def forward(self, x, e):
        a = self.gnn(F.normalize(self.enc(x), dim=1), e)
        return (x - self.dec(a)).square().sum(1)


def vgod(x, edge, seed, g):
    setrng(seed)
    weibo = g == "weibo"
    if weibo:
        y = x - x.min()
        x = y / y.sum(1, keepdim=True).clamp(min=1.0)
    if g in ("flickr_s", "flickr"):
        sd = x.std(dim=0, unbiased=False)
        x = (x - x.mean(dim=0)) / torch.where(sd > 0, sd, torch.ones_like(sd))
    else:
        edge = add_self_loops(edge, num_nodes=len(x))[0]
    var = Variance(x.shape[1]).to(x.device)
    ae = Recon(x.shape[1], weibo).to(x.device)
    opt = lambda m: torch.optim.Adam(
        m.parameters(), lr=0.01 if weibo else 0.005, weight_decay=1.0e-4
    )
    ov = opt(var)
    oa = opt(ae)
    for i in range(100):
        if i < 10:
            noise = negative_sampling(edge, num_nodes=len(x), num_neg_samples=edge.shape[1])
            contrast = var(x, edge).mean() - var(x, noise).mean()
        loss = ae(x, edge).mean()
        oa.zero_grad()
        loss.backward()
        oa.step()
        if i < 10:
            ov.zero_grad()
            contrast.backward()
            ov.step()
    with torch.no_grad():
        z = []
        for net in (ae, var):
            a = net.eval()(x, edge).cpu().numpy()
            z.append((a - a.mean()) / (a.std() or 1.0))
    return z[0] + z[1]


def tests():
    from torch_geometric.data import Data
    from torch_geometric.utils import to_undirected

    torch.set_num_threads(1)
    setrng(697)
    x = torch.randn(31, 9)
    e = to_undirected(torch.randint(0, 31, (2, 110)), num_nodes=len(x))
    e = e[:, e[0] != e[1]]
    z, ed, deg = nr_input(x, e)
    p = params("unit", z, deg)
    ref = GADNRBase(**p)
    fast = RankOneNR(**p)
    fast.load_state_dict(ref.state_dict())
    sett = Data(x=x.clone(), edge_index=e.clone())
    data, _, counts, _ = GADNRBase.process_graph(sett)
    assert (
        torch.equal(counts, deg) and torch.equal(data.x, z) and torch.equal(data.edge_index, ed)
    )

    def eval1(n):
        setrng(707)
        loss, s, *rest = n.loss_func(*n(z, ed), deg)
        loss.backward()
        return (
            s,
            rest[0],
            torch.cat([q.grad.flatten() for q in n.parameters() if q.grad is not None]),
        )

    diffs = []
    for a, b in zip(eval1(ref), eval1(fast)):
        diff = float((a - b).abs().max())
        diffs.append(diff)
        assert torch.allclose(a, b, atol=2.0e-5, rtol=2.0e-5)
    print("PASS graph preprocessing, GADNR scores/KL/backward", diffs)
    n = Variance(9)
    f = n(x, e)
    y = F.normalize(n.proj(x), dim=1)
    direct = torch.stack(
        [
            y[e[0, e[1] == i]].var(0, unbiased=False).sum()
            if (e[1] == i).any()
            else torch.tensor(0.0)
            for i in range(len(x))
        ]
    )
    assert torch.allclose(f, direct, atol=5.0e-6)
    b = torch.autograd.grad(f.sum(), n.proj.weight, retain_graph=True)[0]
    c = torch.autograd.grad(direct.sum(), n.proj.weight)[0]
    assert torch.allclose(b, c, atol=1e-5, rtol=1e-5)
    print(
        "PASS VGOD centered variance and gradient",
        float((f - direct).abs().max()),
        float((b - c).abs().max()),
    )


if __name__ == "__main__":
    tests()
