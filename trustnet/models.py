
import numpy as np

class LogisticRegressionModel:
    """Simple binary logistic regression with L2 regularization.
    We use a single weight vector w (d,) and bias b.
    """
    def __init__(self, dim, l2=1e-4):
        self.w = np.zeros(dim)
        self.b = 0.0
        self.l2 = l2

    def params(self):
        return np.concatenate([self.w, np.array([self.b])])

    def set_params(self, vec):
        self.w = vec[:-1].copy()
        self.b = float(vec[-1])

    def predict_logits(self, X):
        return X @ self.w + self.b

    def predict_proba(self, X):
        z = self.predict_logits(X)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def loss_and_grad(self, X, y):
        """Returns (loss, grad_w, grad_b)"""
        p = self.predict_proba(X)
        eps = 1e-12
        loss = -np.mean(y*np.log(p+eps) + (1-y)*np.log(1-p+eps))
        loss += 0.5*self.l2*np.sum(self.w*self.w)
        diff = (p - y)  # (n,)
        grad_w = (X.T @ diff) / X.shape[0] + self.l2*self.w
        grad_b = np.mean(diff)
        return loss, grad_w, grad_b

    def fit_epoch(self, X, y, lr=0.1, batch_size=64, shuffle=True):
        n = X.shape[0]
        idx = np.arange(n)
        if shuffle:
            np.random.shuffle(idx)
        last_loss = None
        for start in range(0, n, batch_size):
            sel = idx[start:start+batch_size]
            last_loss, gw, gb = self.loss_and_grad(X[sel], y[sel])
            self.w -= lr * gw
            self.b -= lr * gb
        return float(last_loss if last_loss is not None else 0.0)
