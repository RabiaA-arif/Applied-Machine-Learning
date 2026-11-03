"""Approximation Theory Perspective on Machine Learning: a NumPy lab.

Run:
    python3 approximation_theory_lab.py

Outputs figures in ./approximation_lab_outputs/.
Only NumPy and Matplotlib are required.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path("approximation_lab_outputs")
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(7)


def target_1d(x):
    """A smooth periodic target, ideal for Fourier approximation."""
    return np.sin(2 * np.pi * x) + 0.35 * np.cos(8 * np.pi * x) + 0.15 * np.sin(18 * np.pi * x)


def fourier_design(x, degree):
    cols = [np.ones_like(x)]
    for k in range(1, degree + 1):
        cols += [np.cos(2 * np.pi * k * x), np.sin(2 * np.pi * k * x)]
    return np.column_stack(cols)


def ridge_fit(X, y, lam=1e-8):
    reg = lam * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def rbf_design(x, centers, bandwidth):
    return np.exp(-0.5 * ((x[:, None] - centers[None, :]) / bandwidth) ** 2)


def approximation_comparison():
    x_train = RNG.uniform(0, 1, 80)
    y_train = target_1d(x_train) + 0.08 * RNG.normal(size=x_train.size)
    x_test = np.linspace(0, 1, 2000)
    y_test = target_1d(x_test)
    degrees = [1, 2, 3, 5, 8, 12, 18, 25]
    fourier_err, rbf_err = [], []
    for degree in degrees:
        beta = ridge_fit(fourier_design(x_train, degree), y_train)
        fourier_err.append(np.sqrt(np.mean((fourier_design(x_test, degree) @ beta - y_test) ** 2)))
        centers = np.linspace(0, 1, 2 * degree + 1)
        Phi = rbf_design(x_train, centers, bandwidth=0.08 / max(1, degree / 4))
        alpha = ridge_fit(Phi, y_train, lam=1e-4)
        rbf_err.append(np.sqrt(np.mean((rbf_design(x_test, centers, 0.08 / max(1, degree / 4)) @ alpha - y_test) ** 2)))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].scatter(x_train, y_train, s=12, label="observations")
    beta = ridge_fit(fourier_design(x_train, 8), y_train)
    ax[0].plot(x_test, y_test, lw=2, label="target f")
    ax[0].plot(x_test, fourier_design(x_test, 8) @ beta, label="Fourier Πₙ")
    ax[0].set_title("Constructive approximation")
    ax[0].legend()
    ax[1].plot(degrees, fourier_err, "o-", label="Fourier least squares")
    ax[1].plot(degrees, rbf_err, "o-", label="RBF kernel ridge")
    ax[1].set_xlabel("complexity parameter")
    ax[1].set_ylabel("test L2 error")
    ax[1].set_yscale("log")
    ax[1].set_title("Degree of approximation vs complexity")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "01_approximation_spaces.png", dpi=160); plt.close(fig)
    print("Fourier test errors:", dict(zip(degrees, np.round(fourier_err, 4))))


class MLP:
    """Small fully-connected tanh network for regression, written from scratch."""
    def __init__(self, widths, seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for a, c in zip(widths[:-1], widths[1:]):
            self.W.append(rng.normal(0, np.sqrt(2 / (a + c)), size=(a, c)))
            self.b.append(np.zeros(c))

    def forward(self, X):
        acts = [X]
        for i in range(len(self.W) - 1):
            acts.append(np.tanh(acts[-1] @ self.W[i] + self.b[i]))
        acts.append(acts[-1] @ self.W[-1] + self.b[-1])
        return acts[-1], acts

    def fit(self, X, y, steps=4000, lr=0.02):
        y = y.reshape(-1, 1)
        losses = []
        for step in range(steps):
            pred, acts = self.forward(X)
            err = pred - y
            losses.append(float(np.mean(err ** 2)))
            d = 2 * err / len(X)
            gW, gb = [None] * len(self.W), [None] * len(self.b)
            for i in range(len(self.W) - 1, -1, -1):
                gW[i] = acts[i].T @ d
                gb[i] = d.sum(axis=0)
                if i > 0:
                    d = (d @ self.W[i].T) * (1 - acts[i] ** 2)
            for i in range(len(self.W)):
                self.W[i] -= lr * gW[i]; self.b[i] -= lr * gb[i]
        return losses


def compositional_target(X):
    # A low-dimensional compositional structure: g(h1(x1,x2), h2(x3,x4)).
    h1 = np.sin(2 * X[:, 0]) + X[:, 1] ** 2
    h2 = np.cos(3 * X[:, 2]) - X[:, 3]
    return np.sin(h1 + 0.7 * h2)


def deep_vs_shallow():
    X = RNG.uniform(-1, 1, (1800, 4)); y = compositional_target(X)
    Xtr, Xte, ytr, yte = X[:1200], X[1200:], y[:1200], y[1200:]
    shallow = MLP([4, 64, 1], seed=1)
    deep = MLP([4, 24, 24, 1], seed=1)
    ls = shallow.fit(Xtr, ytr, steps=3500, lr=0.025)
    ld = deep.fit(Xtr, ytr, steps=3500, lr=0.025)
    es = np.sqrt(np.mean((shallow.forward(Xte)[0].ravel() - yte) ** 2))
    ed = np.sqrt(np.mean((deep.forward(Xte)[0].ravel() - yte) ** 2))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ls, label=f"shallow [4,64,1], test RMSE={es:.3f}")
    ax.plot(ld, label=f"deep [4,24,24,1], test RMSE={ed:.3f}")
    ax.set_yscale("log"); ax.set_xlabel("gradient steps"); ax.set_ylabel("training MSE")
    ax.set_title("Depth as an inductive bias for compositional functions")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "02_shallow_vs_deep.png", dpi=160); plt.close(fig)
    print(f"Deep vs shallow test RMSE: {ed:.4f} vs {es:.4f}")


def two_moons(n=1000):
    t = RNG.uniform(0, np.pi, n // 2)
    a = np.column_stack([np.cos(t), np.sin(t)])
    b = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    X = np.vstack([a, b]) + 0.08 * RNG.normal(size=(n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return X, y


def manifold_signal_separation():
    X, y = two_moons(1200)
    model = MLP([2, 32, 32, 1], seed=4)
    loss = model.fit(X[:900], y[:900], steps=3500, lr=0.04)
    score = 1 / (1 + np.exp(-model.forward(X[900:])[0].ravel()))
    acc = np.mean((score > 0.5) == y[900:])
    xx, yy = np.meshgrid(np.linspace(X[:,0].min()-0.2, X[:,0].max()+0.2, 220), np.linspace(X[:,1].min()-0.2, X[:,1].max()+0.2, 220))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    zz = (model.forward(grid)[0].ravel() > 0).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, zz, alpha=0.2, levels=[-0.5, 0.5, 1.5], cmap="coolwarm")
    ax.scatter(X[:,0], X[:,1], c=y, s=8, cmap="coolwarm")
    ax.set_title(f"Manifold-like data and signal separation (test accuracy={acc:.3f})")
    fig.tight_layout(); fig.savefig(OUT / "03_manifold_signal_separation.png", dpi=160); plt.close(fig)
    print(f"Two-moons test accuracy: {acc:.4f}")


if __name__ == "__main__":
    approximation_comparison()
    deep_vs_shallow()
    manifold_signal_separation()
    print(f"Saved figures to {OUT.resolve()}")
