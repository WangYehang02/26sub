"""Sparse implementation of the published TAM recipe. No labelled examples, checkpoint selection or dense complements."""

import numpy as np, torch, scipy.sparse as sp
import torch.nn as nn
import torch.nn.functional as fn
from .statnets import setrng
from torch_geometric.utils import to_undirected
import time


class ConstantMatrix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, AT, h):
        ctx.a = AT
        return torch.mm(A, h)

    @staticmethod
    def backward(ctx, g):
        return None, None, torch.mm(ctx.a, g.contiguous())


def multiply(A, h):
    return ConstantMatrix.apply(A, A, h)


def csr(mat, device):
    a = mat.tocsr()
    a.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(a.indptr, dtype=torch.int32, device=device),
        torch.as_tensor(a.indices, dtype=torch.int32, device=device),
        torch.as_tensor(a.data, dtype=torch.float32, device=device),
        size=a.shape,
        device=device,
    )


class AffinityNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.first = nn.Linear(d, 256, bias=False)
        self.a1 = nn.PReLU()
        nn.init.xavier_uniform_(self.first.weight)
        self.b1 = nn.Parameter(torch.zeros(256))
        self.second = nn.Linear(256, 128, bias=False)
        self.a2 = nn.PReLU()
        nn.init.xavier_uniform_(self.second.weight)
        self.b2 = nn.Parameter(torch.zeros(128))
        self.act = nn.PReLU()
        self.penalty = nn.Linear(128, 256, bias=False)
        self.unused = nn.Linear(128, 256, bias=False)

    def forward(self, x, xt, H):
        if xt is not None:
            z = ConstantMatrix.apply(x, xt, self.first.weight.T.contiguous())
        else:
            z = self.first(x)
        h = self.a1(multiply(H, z) + self.b1)
        return self.a2(multiply(H, self.second(h)) + self.b2)


def loss_and_aff(model, x, xt, H, A, degree, nonedge, regularize):
    h = model(x, xt, H)
    u = fn.normalize(h, dim=1, eps=1.0e-12)
    aff = (u * multiply(A, u)).sum(1) / degree
    objective = -aff.sum()
    if regularize:
        v = fn.normalize(model.penalty(h), dim=1, eps=1.0e-12)
        rest = v.sum(0, keepdim=True) - multiply(A, v)
        objective = objective + ((v * rest).sum(1) * nonedge).sum()
    return objective, aff


def dist(raw, src, dst):
    # On the input edges only. Both graph orientations have the same Euclidean distance.
    if np.count_nonzero(raw) < 0.09 * raw.size:
        X = sp.csr_matrix(raw)
        res = []
        for i in range(0, len(src), 8192):
            sl = slice(i, i + 8192)
            k = X[src[sl]] - X[dst[sl]]
            res.append(np.sqrt(np.asarray(k.multiply(k).sum(1)).ravel()))
    else:
        res = []
        batch = max(1, 1800000 // raw.shape[1])
        for i in range(0, len(src), batch):
            sl = slice(i, i + batch)
            d = raw[src[sl]] - raw[dst[sl]]
            res.append(np.sqrt((d * d).sum(1)))
    return np.concatenate(res)


def cuts(A, distances, rng):
    co = A.tocoo()
    s, d = co.row, co.col
    value = (
        distances[co.row * A.shape[0] + co.col] if isinstance(distances, dict) else distances
    )
    mask0 = value > 0
    if not mask0.any():
        return A.copy(), value
    threshold = value[mask0].mean()
    maxima = np.zeros(A.shape[0], np.float32)
    np.maximum.at(maxima, s, value)
    can = maxima > threshold
    loc = maxima.copy()
    loc[can] = threshold + (maxima[can] - threshold) * rng.random_sample(int(can.sum())).astype(
        np.float32
    )
    # Symmetric union of surviving directed arcs.
    select = value <= np.maximum(loc[s], loc[d])
    out = sp.csr_matrix(
        (np.ones(int(select.sum()), np.float32), (s[select], d[select])), shape=A.shape
    )
    return out, value[select]


def graph_features(raw, e, dev):
    n = len(raw)
    edge = e.detach().cpu().numpy()
    a = sp.csr_matrix((np.ones(edge.shape[1], np.float32), tuple(edge)), shape=(n, n))
    a = a.maximum(a.T)
    a.setdiag(1.0)
    a.eliminate_zeros()
    a.sort_indices()
    a.data[:] = 1.0
    co = a.tocoo()
    distances = dist(raw, co.row, co.col)
    return a, distances


def scales(m, dev):
    deg = np.diff(m.indptr).astype(np.float32)
    inv = deg ** (-0.5)
    co = m.tocoo()
    v = co.data * inv[co.col] * inv[co.row]
    return csr(sp.csr_matrix((v, (co.row, co.col)), shape=m.shape), dev)


def train_net(model, x, xt, H, A, degree, nonedge, reg, capture=True, steps=500):
    # The reference train.py clears gradients once before each independent LAMNet.
    opt = torch.optim.Adam(
        model.parameters(), lr=1.0e-5, weight_decay=0.0, fused=x.is_cuda, capturable=x.is_cuda
    )
    opt.zero_grad()

    def step():
        loss, aff = loss_and_aff(model, x, xt, H, A, degree, nonedge, reg)
        loss.backward()
        opt.step()
        return aff.detach()

    if capture and x.is_cuda and steps > 5:
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            z = step()
        for _ in range(steps - 3):
            graph.replay()
        out = z.clone()
    else:
        for _ in range(steps):
            out = step()
    return out


def prepare_x(x, raw):
    if np.count_nonzero(raw) < 0.09 * raw.size:
        X = sp.csr_matrix(raw)
        return csr(X, x.device), csr(X.T, x.device)
    return x, None


def _single(x, edge, seed, g, raw, reg, capture):
    setrng(seed)
    rng = np.random.RandomState(seed)
    device = x.device
    n = len(x)
    if g in ("amazon", "amazon_all", "yelpchi", "yelpchi_all"):
        row = raw.sum(1, keepdims=True)
        raw = np.divide(raw, row, out=np.zeros_like(raw), where=row != 0)
        x = torch.from_numpy(raw).to(device)
    org, distances = graph_features(raw, edge, device)
    degree = torch.as_tensor(np.diff(org.indptr), dtype=x.dtype, device=device)
    nonedge = torch.where(degree < n, (n - degree).reciprocal(), 0.0)
    A = csr(org, device)
    parts, xt = prepare_x(x, raw)
    adj = [(org, distances)] * 3
    stacks = []
    # RAM and GPU buffers are reused. Each round still creates a fresh initialization and Adam state.
    for level in range(4):
        per = []
        for j in range(3):
            new, dl = cuts(*adj[j], rng)
            adj[j] = new, dl
            H = scales(new, device)
            model = AffinityNet(raw.shape[1]).to(device).train()
            per.append(train_net(model, parts, xt, H, A, degree, nonedge, reg, capture=capture))
            del model, H
        stacks.append(torch.stack(per).mean(0))
    affinity = torch.stack(stacks).mean(0).cpu().numpy()
    return 1.0 - (affinity - affinity.min()) / (np.ptp(affinity) or 1.0)


def tam(x, edge, seed, g, raw, reg):
    if not x.is_cuda:
        return _single(x, edge, seed, g, raw, reg, False)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        score = _single(x, edge, seed, g, raw, reg, True)
    s.synchronize()
    return score


def unit():
    torch.set_num_threads(1)
    setrng(57006)
    rng = np.random.RandomState(128)
    X = rng.normal(size=(41, 27)).astype(np.float32)
    X[0, :] = 0.0
    edges = torch.from_numpy(rng.randint(0, 41, size=(2, 130)))
    graph, D = graph_features(X, edges, "cpu")
    ad, dl = cuts(graph, D, rng)
    n = graph.shape[0]
    A = csr(graph, "cpu")
    H = scales(ad, "cpu")
    dg = torch.from_numpy(np.diff(graph.indptr)).float()
    inv = torch.where(dg < n, (n - dg).reciprocal(), 0.0)
    model = AffinityNet(27)
    x = torch.from_numpy(X)
    loss, aff = loss_and_aff(model, x, None, H, A, dg, inv, True)
    Xc = csr(sp.csr_matrix(X), "cpu")
    XT = csr(sp.csr_matrix(X.T), "cpu")
    ls, af = loss_and_aff(model, Xc, XT, H, A, dg, inv, True)
    hd = H.to_dense()
    full = A.to_dense()
    h = model.a1(hd @ model.first(x) + model.b1)
    h = model.a2(hd @ model.second(h) + model.b2)
    u = fn.normalize(h, dim=1)
    v = fn.normalize(model.penalty(h), dim=1)
    msg = ((u @ u.T) * full).sum(1) / dg
    target = -msg.sum() + (((v @ v.T) * (1 - full)).sum(1) * inv).sum()
    p = [model.first.weight, model.second.weight, model.penalty.weight]

    def gd(value):
        return torch.cat([k.ravel() for k in torch.autograd.grad(value, p)])

    g1 = gd(target)
    g2 = gd(ls)
    g3 = gd(loss)
    d = [
        (k - l).abs().max().item()
        for k, l in [(g1, g2), (g1, g3), (loss, target), (ls, target), (msg, aff), (msg, af)]
    ]
    assert max(d) < 2e-5, d
    print("PASS sparse affinities, complement and gradients", d)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        x = Xc.to(device)
        xt = XT.to(device)
        H = H.to(device)
        A = A.to(device)
        dg = dg.to(device)
        inv = inv.to(device)

        def trial(cap):
            setrng(3064)
            mod = AffinityNet(27).to(device)
            return train_net(mod, x, xt, H, A, dg, inv, True, capture=cap, steps=20).cpu()

        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            a, b = trial(False), trial(True)
        st.synchronize()
        err = (a - b).abs().max().item()
        print("CUDA replay vs eager final vector deviation", err)
        assert err < 1.0e-4
    print("COMPLETE")


if __name__ == "__main__":
    unit()
