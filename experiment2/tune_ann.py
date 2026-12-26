# -*- coding: utf-8 -*-
"""神经网络超参搜索：仅在 train 上做 5 折 CV 选择，test 只在最后验一次。"""
import numpy as np
exec(open("explore_features.py", encoding="utf-8").read().split('print("变体')[0])
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

SEED = 42

class MLP:
    """通用层数的全连接网络（手写前向/反向），He 初始化，隐藏层 ReLU，输出 Sigmoid。"""
    def __init__(self, sizes, seed=SEED):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1])) for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]

    @staticmethod
    def relu(z): return np.maximum(0, z)
    @staticmethod
    def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def forward(self, X):
        acts = [X]
        a = X
        for i in range(len(self.W) - 1):
            a = self.relu(a @ self.W[i] + self.b[i])
            acts.append(a)
        a = self.sigmoid(a @ self.W[-1] + self.b[-1])
        acts.append(a)
        return a, acts

    def backward(self, acts, y):
        n = acts[0].shape[0]
        L = len(self.W)
        delta = (acts[-1] - y.reshape(-1, 1)) / n
        dW, db = [None] * L, [None] * L
        for i in range(L - 1, -1, -1):
            dW[i] = acts[i].T @ delta
            db[i] = delta.sum(0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (acts[i] > 0)
        return dW, db

    def predict(self, X):
        return (self.forward(X)[0].ravel() >= 0.5).astype(int)


def bce(p, y, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def train(Xtr, ytr, hidden=(32, 16), lr=0.01, epochs=300, batch=32, l2=0.0,
          Xval=None, yval=None, patience=40, seed=SEED):
    net = MLP([Xtr.shape[1], *hidden, 1], seed=seed)
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    best, best_state, wait = np.inf, None, 0
    for ep in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch):
            b = idx[s:s + batch]
            _, acts = net.forward(Xtr[b])
            dW, db = net.backward(acts, ytr[b])
            for i in range(len(dW)):
                if l2:
                    dW[i] = dW[i] + l2 * net.W[i]
                net.W[i] -= lr * dW[i]
                net.b[i] -= lr * db[i]
        if Xval is not None and ep % 5 == 0:
            vl = bce(net.forward(Xval)[0], yval.reshape(-1, 1))
            if vl < best - 1e-5:
                best, best_state, wait = vl, ([w.copy() for w in net.W], [b.copy() for b in net.b]), 0
            else:
                wait += 5
                if wait >= patience:
                    break
    if best_state is not None:
        net.W, net.b = best_state
    return net


f_tr, f_te = features(tr, 3), features(te, 3)
Xtr_all, Xte_all = prep(f_tr, f_te)
ytr_all = y

skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
print(f"{'hidden':<10}{'lr':>7}{'l2':>8}{'CV准确率':>10}")
best_cfg, best_cv = None, -1
for hidden in [(32, 16), (32,), (16, 8)]:
    for lr in [0.01, 0.03, 0.1]:
        for l2 in [0, 1e-3, 1e-2]:
            scores = []
            for tri, vai in skf.split(Xtr_all, ytr_all):
                net = train(Xtr_all[tri], ytr_all[tri], hidden=hidden, lr=lr, l2=l2,
                            Xval=Xtr_all[vai], yval=ytr_all[vai])
                scores.append(accuracy_score(ytr_all[vai], net.predict(Xtr_all[vai])))
            cv_acc = float(np.mean(scores))
            if cv_acc > best_cv:
                best_cv, best_cfg = cv_acc, (hidden, lr, l2)
            print(f"{str(hidden):<10}{lr:>7}{l2:>8}{cv_acc:>10.4f}")

print("\nCV 最优配置:", best_cfg, "CV=%.4f" % best_cv)
hidden, lr, l2 = best_cfg
net = train(Xtr_all, ytr_all, hidden=hidden, lr=lr, l2=l2, epochs=400)
print("test 准确率: %.4f" % accuracy_score(gt, net.predict(Xte_all)))

