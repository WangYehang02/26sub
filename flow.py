"""One geometry and midpoint flow probes. Neither labels nor split IDs are arguments."""

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from sklearn.decomposition import TruncatedSVD
import torch
from torch import nn
from increment import normalized, ranks
from empirical import sqnorm, mmse

FIT_SEEDS = (1601, 1602, 1603, 1604, 1605)


def rowunit(x):
    length = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float64))
    scale = np.where(length == 0, 1.0, length).astype("float32")
    return x / scale[:, None]


def affinity(x, src, dst, block):
    for start in range(0, len(src), block):
        part = slice(start, start + block)
        yield part, np.clip(np.einsum("ij,ij->i", x[src[part]], x[dst[part]]), -1.0, 1.0)


def context_rank(x, src, dst, W, degree):
    z = rowunit(x)
    width = min(64, x.shape[1] - 1, x.shape[0] - 1)
    if width > 0 and z.any():
        encoder = TruncatedSVD(n_components=width, n_iter=7, random_state=1729)
        z = rowunit(encoder.fit_transform(sparse.csr_matrix(z)))
    sim = np.zeros(len(x))
    for sl, val in affinity(z, src, dst, 8192):
        np.add.at(sim, dst[sl], val)
    divisor = np.maximum(1, degree)
    sim /= divisor
    hood = (W @ z) / divisor[:, None]
    bins = np.floor(np.log2(divisor)).astype(int)
    contrast = np.full(len(x), np.nan)
    for k in range(int(bins.max()) + 1):
        ix = np.flatnonzero((degree > 0) & (bins == k))
        if ix.size < 2:
            continue
        peers = hood[ix]
        alt = (peers.sum(0, dtype=np.float64) - peers) / (ix.size - 1)
        contrast[ix] = np.einsum("ij,ij->i", z[ix], alt) - sim[ix]
    valid = np.isfinite(contrast)
    initial = np.full(len(x), 0.5)
    if valid.sum() >= 2:
        initial[valid] = normalized(contrast[valid])
    return normalized(initial)


def edge_rank(x, src, dst, degree):
    if len(src) < 2:
        return np.full(len(x), 0.5)
    similarities = np.empty(len(src), np.float32)
    for sl, v in affinity(rowunit(x), src, dst, max(1, 2000000 // x.shape[1])):
        similarities[sl] = v
    discrepancy = 0.5 - normalized(similarities)
    total = np.bincount(dst, weights=discrepancy, minlength=len(x))
    return normalized(total / np.sqrt(np.maximum(1, degree)))


def geometry(x, edge):
    """A and B are evaluated on the same features and reference."""
    x = np.asarray(x, dtype=np.float32, order="C")
    edge = np.asarray(edge, dtype=np.int64)
    n = len(x)
    src, dst = edge[:, edge[0] != edge[1]]
    degree = np.bincount(dst, minlength=n)
    W = sparse.csr_matrix((np.ones(src.size, np.float32), (dst, src)), shape=(n, n))
    P = context_rank(x, src, dst, W, degree)
    D = edge_rank(x, src, dst, degree)
    energy = np.zeros(n)
    for start in range(0, x.shape[1], 128):
        energy += sqnorm(x[:, start : start + 128].astype(float))
    lengths = np.sqrt(energy)
    floor = max(1e-10, 0.01 * np.median(lengths))
    f = np.column_stack(
        (
            np.log1p(degree),
            np.log(np.maximum(lengths, floor)),
            P,
            D,
            (W @ P) / np.maximum(1, degree),
            (W @ D) / np.maximum(1, degree),
        )
    )
    f = np.clip((f - f.mean(0)) / np.maximum(1.0e-6, f.std(0)), -6, 6).astype(np.float32)
    share = energy / energy.sum() if energy.sum() > 0 else np.zeros(n)
    r = normalized(share + degree / max(1, degree.sum()))
    # Retain the centering and uncentering order used by the original score.
    A = (0.5 + (r - 0.5) + normalized(P)) / 2
    B = (P + D) * 0.5
    ref = B <= np.quantile(B, 0.8)
    assert np.isfinite(f).all() and ref.sum() >= 2
    return dict(P=P, Dgeom=D, degree=degree, scale=r, A=A, B=B, f=f, ref=ref)


def gaussian(f, ref):
    """Gaussian-reference residual energies measured at f/2 and at f."""
    x = f.astype(float, order="C")
    d = x.shape[1]
    Y = x[ref]
    mu = Y.mean(0)
    Y = Y - mu
    cov = Y.T @ Y / len(Y)
    eye = np.eye(d)
    residual = 2 * solve(eye + cov, (x - mu).T, assume_a="pos").T
    gain = solve(0.25 * cov + 0.25 * eye, (0.5 * cov - 0.5 * eye).T, assume_a="pos").T
    full = x - mu - (x - 0.5 * mu) @ gain.T
    return sqnorm(residual) / d, sqnorm(full) / d


class Field(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + 3, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, d),
        )

    def forward(self, u, t):
        return self.net(
            torch.cat((u, t, torch.cos(t * 3.14159265), torch.sin(t * 3.14159265)), 1)
        )


def fit(x, mask, seed):
    torch.manual_seed(seed)
    pool = x[mask]
    model = Field(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    for step in range(800):
        if step == 640:
            optimizer.param_groups[0]["lr"] = 0.0005
        y = pool[torch.randint(len(pool), (1024,))]
        eps = torch.randn_like(y)
        t = torch.rand((len(y), 1))
        pred = model(t * y + (1 - t) * eps, t)
        loss = (pred - (y - eps)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def neural(f, ref, compute_full=False):
    X = torch.from_numpy(f)
    mask = torch.from_numpy(ref)
    t = X.new_full((len(f), 1), 0.5)
    main = []
    full = []
    residuals = []
    for s in FIT_SEEDS:
        model = fit(X, mask, s)
        with torch.no_grad():
            r = (X - model(0.5 * X, t)).numpy()
            residuals.append(r)
            main.append(sqnorm(r.astype(float)) / f.shape[1])
            if compute_full:
                # This separate historical probe used float32 reduction.
                full.append(((X - model(X, t)).numpy() ** 2).mean(1))
    return np.stack(main), np.stack(full) if compute_full else None, np.stack(residuals)


def reference_set(v, gid, seed, kind):
    if kind == "R":
        return v["ref"]
    if kind != "U":
        raise ValueError(kind)
    priority = np.random.default_rng([3001701, gid, seed]).permutation(len(v["f"]))
    chosen = np.zeros(len(priority), bool)
    chosen[priority[: v["ref"].sum()]] = True
    return chosen


def compute(v, gid, seed, reference="R", diagnostics=False):
    """Return score arrays and optional diagnostic vectors before any evaluation."""
    mask = reference_set(v, gid, seed, reference)
    f = v["f"]
    x = f.astype(float)
    eN, legacy, res = neural(f, mask, diagnostics)
    eG, old = gaussian(f, mask)
    eK = mmse(x, x, mask, np.arange(len(x)))
    scores = dict(
        Z=sqnorm(x) / x.shape[1],
        G=eG,
        K=eK["eK"],
        Kloo=eK["eKloo"],
        NN=eK["nn"],
        KDE=eK["D"],
        N=eN,
    )
    if diagnostics:
        scores.update(G_full=old, N_full=legacy)
    return scores, dict(mask=mask, neural=res, kernel=eK["k"])
