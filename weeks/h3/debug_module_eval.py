"""Debug drill D2: eval mode in a small NumPy NN library.

Setting: a needle-style Module system (DLSys HW2) written in NumPy. `make_model`
builds Linear -> BatchNorm1d -> ReLU -> Dropout -> Linear and runs 50
training-mode batches so that BatchNorm has running statistics. `predict` calls
`model.eval()` and classifies in mini-batches, and afterwards `model.training`
is False, as it should be.

Symptom: predictions depend on the batch size you predict with. Batch size 100
and batch size 1 agree on only about a third of the images, and at batch size 1
every image gets the same class. Two eval passes over the same data disagree.
Nothing crashes. Find the one silent bug and fix it.
Run `python weeks/h3/debug_module_eval.py`.
"""
import numpy as np


class Module:
    def __init__(self):
        self.training = True

    def _children(self):
        out = []
        for v in self.__dict__.values():
            if isinstance(v, Module):
                out.append(v)
            elif isinstance(v, list):
                out.extend(u for u in v if isinstance(u, Module))
        return out

    def train(self):
        self.training = True
        for m in self._children():
            m.train()
        return self

    def eval(self):
        self.training = False
        for m in self._children():
            m.eval()
        return self

    def __call__(self, x):
        return self.forward(x)


class Linear(Module):
    def __init__(self, n_in, n_out, rng):
        super().__init__()
        bound = np.sqrt(6.0 / n_in)  # Kaiming uniform with the ReLU gain, as in HW2
        self.weight = rng.uniform(-bound, bound, size=(n_in, n_out)).astype(np.float32)
        self.bias = np.zeros((1, n_out), dtype=np.float32)

    def forward(self, x):
        return x @ self.weight + self.bias


class BatchNorm1d(Module):
    def __init__(self, dim, momentum=0.1, eps=1e-5):
        super().__init__()
        self.weight, self.bias = np.ones(dim, np.float32), np.zeros(dim, np.float32)
        self.running_mean, self.running_var = np.zeros(dim, np.float32), np.ones(dim, np.float32)
        self.momentum, self.eps = momentum, eps

    def forward(self, x):
        if self.training:
            mu, var, m = x.mean(axis=0), x.var(axis=0), self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mu
            self.running_var = (1 - m) * self.running_var + m * var
        else:
            mu, var = self.running_mean, self.running_var
        return self.weight * (x - mu) / np.sqrt(var + self.eps) + self.bias


class ReLU(Module):
    def forward(self, x):
        return np.maximum(x, 0)


class Dropout(Module):
    def __init__(self, p, rng):
        super().__init__()
        self.p, self.rng = p, rng

    def forward(self, x):
        if not self.training:
            return x
        return x * (self.rng.random(x.shape) >= self.p) / (1 - self.p)  # inverted dropout


class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        self.modules = modules

    def forward(self, x):
        for m in self.modules:
            x = m(x)
        return x


def make_model(seed=0, n_in=8, hidden=32, n_out=3):
    """An MLP whose BatchNorm holds running statistics from 50 training-mode batches."""
    rng = np.random.default_rng(seed)
    model = Sequential(Linear(n_in, hidden, rng), BatchNorm1d(hidden), ReLU(),
                       Dropout(0.3, rng), Linear(hidden, n_out, rng)).train()
    for _ in range(50):
        model(rng.normal(1.0, 2.0, size=(64, n_in)).astype(np.float32))
    return model


def predict(model, X, batch_size=100):
    model.eval()
    return np.concatenate([model(X[i:i + batch_size]).argmax(axis=1) for i in range(0, len(X), batch_size)])


if __name__ == "__main__":
    X = np.random.default_rng(1).normal(1.0, 2.0, size=(300, 8)).astype(np.float32)
    model = make_model()
    p100, p1 = predict(model, X, 100), predict(model, X, 1)
    print("model.training after predict  :", model.training)
    print("agreement, batch 100 vs 1     :", (p100 == p1).mean())
    print("distinct classes at batch 1   :", np.unique(p1).size)
    print("two eval passes agree         :", bool((predict(model, X, 100) == p100).all()))
