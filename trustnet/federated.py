
import numpy as np
from .models import LogisticRegressionModel

def cosine_sim(a, b, eps=1e-12):
    return float(a @ b) / (np.linalg.norm(a)+eps) / (np.linalg.norm(b)+eps)

class TrustNetTrainer:
    def __init__(self, n_clients=10, dim=20, l2=1e-4, alpha=0.8, lam=1.0, seed=0):
        self.n = n_clients
        self.dim = dim
        self.alpha = alpha
        self.lam = lam
        self.rng = np.random.default_rng(seed)
        self.clients = [LogisticRegressionModel(dim, l2=l2) for _ in range(n_clients)]
        self.global_model = LogisticRegressionModel(dim, l2=l2)
        self.T = self.rng.uniform(0.5, 1.0, size=(n_clients, n_clients))
        np.fill_diagonal(self.T, 1.0)

    def get_params(self):
        return np.array([c.params() for c in self.clients])

    def set_global(self, vec):
        self.global_model.set_params(vec)
        for c in self.clients:
            c.set_params(vec)

    def local_train_round(self, client_data, lr=0.1, batch=64, epochs=1):
        updates = []
        last_loss = 0.0
        for i, (X, y) in enumerate(client_data):
            self.clients[i].set_params(self.global_model.params())
            for _ in range(epochs):
                last_loss = self.clients[i].fit_epoch(X, y, lr=lr, batch_size=batch, shuffle=True)
            updates.append(self.clients[i].params())
        return np.array(updates), float(last_loss)

    def update_trust(self, client_params):
        n = self.n
        for i in range(n):
            for j in range(n):
                if i == j:
                    self.T[i,j] = 1.0
                    continue
                d = np.linalg.norm(client_params[i] - client_params[j])
                new = np.exp(-self.lam * (d**2))
                self.T[i,j] = self.alpha * self.T[i,j] + (1-self.alpha) * new
        return self.T

    def aggregate(self, client_params):
        weights = self.T.sum(axis=1)
        weights = np.maximum(1e-12, weights)
        weights = weights / weights.sum()
        agg = np.tensordot(weights, client_params, axes=1)
        self.global_model.set_params(agg)
        return agg, weights

    def evaluate(self, X, y):
        pred = self.global_model.predict(X)
        return float((pred == y).mean())
