
import numpy as np

def make_synthetic_binary(n_samples=10000, dim=20, seed=0, shift=0.75):
    """Create a linearly-separable-ish dataset with Gaussian clusters."""
    rng = np.random.default_rng(seed)
    w_true = rng.normal(size=dim)
    w_true /= np.linalg.norm(w_true) + 1e-9

    X = rng.normal(size=(n_samples, dim))
    logits = X @ w_true + shift*rng.standard_normal(n_samples)
    y = (logits > 0).astype(int)
    # standardize X
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return X, y

def train_test_split(X, y, test_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_test = int(n*test_ratio)
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return (X[train_idx], y[train_idx]), (X[test_idx], y[test_idx])

def partition_clients(X, y, n_clients=10, hetero_alpha=0.5, seed=0):
    """Dirichlet-based label proportion heterogeneity across clients.
    Returns list of (X_i, y_i).
    """
    rng = np.random.default_rng(seed)
    idx0 = np.where(y==0)[0]
    idx1 = np.where(y==1)[0]
    rng.shuffle(idx0); rng.shuffle(idx1)
    sizes0 = np.maximum(1, (rng.dirichlet([hetero_alpha]*n_clients) * len(idx0)).astype(int))
    sizes1 = np.maximum(1, (rng.dirichlet([hetero_alpha]*n_clients) * len(idx1)).astype(int))
    sizes0[-1] += len(idx0) - sizes0.sum()
    sizes1[-1] += len(idx1) - sizes1.sum()
    parts = []
    p0 = 0; p1 = 0
    for i in range(n_clients):
        sel0 = idx0[p0:p0+sizes0[i]]; p0 += sizes0[i]
        sel1 = idx1[p1:p1+sizes1[i]]; p1 += sizes1[i]
        sel = np.concatenate([sel0, sel1])
        rng.shuffle(sel)
        parts.append((X[sel], y[sel]))
    return parts
