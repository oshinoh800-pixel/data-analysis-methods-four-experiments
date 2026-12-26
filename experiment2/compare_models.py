# -*- coding: utf-8 -*-
"""5×5 重复分层交叉验证稳定比较候选方案；test 每个方案只评一次。"""
import numpy as np
from common import matrices, train, SEED
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score

X3, X3te, y, gt, cols = matrices(3)
X0, X0te, _, _, _ = matrices(0)
print("改进特征 (%d 维): %s" % (len(cols), cols))

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
splits = list(rskf.split(X3, y))


class AnnWrap:
    def __init__(self, hidden=(32,), lr=0.1, l2=0.01, epochs=400):
        self.p = (hidden, lr, l2, epochs)

    def fit_es(self, X, y_, Xv, yv):
        self.net = train(X, y_, hidden=self.p[0], lr=self.p[1], l2=self.p[2],
                         epochs=self.p[3], Xval=Xv, yval=yv)

    def fit(self, X, y_):
        self.net = train(X, y_, hidden=self.p[0], lr=self.p[1], l2=self.p[2], epochs=self.p[3])
        return self

    def proba(self, X): return self.net.proba(X)
    def predict(self, X): return self.net.predict(X)


class Ensemble:
    def __init__(self, k=11):
        self.k = k
    def fit(self, X, y_):
        self.knn = KNeighborsClassifier(self.k).fit(X, y_)
        self.ann = AnnWrap().fit(X, y_)
        return self
    def fit_es(self, X, y_, Xv, yv):
        self.knn = KNeighborsClassifier(self.k).fit(X, y_)
        self.ann = AnnWrap(); self.ann.fit_es(X, y_, Xv, yv)
    def proba(self, X): return (self.knn.predict_proba(X)[:, 1] + self.ann.proba(X)) / 2
    def predict(self, X): return (self.proba(X) >= 0.5).astype(int)


def cv_of(mk, X, use_es=False):
    accs = []
    for tri, vai in splits:
        m = mk()
        if use_es:
            m.fit_es(X[tri], y[tri], X[vai], y[vai])
        else:
            m.fit(X[tri], y[tri])
        accs.append(accuracy_score(y[vai], m.predict(X[vai])))
    return float(np.mean(accs)), float(np.std(accs))


cands = [
    ("KNN 基线特征 k=7（原方案）", lambda: KNeighborsClassifier(7), X0, X0te, False),
    ("KNN 改进特征 k=7", lambda: KNeighborsClassifier(7), X3, X3te, False),
    ("KNN 改进特征 k=11", lambda: KNeighborsClassifier(11), X3, X3te, False),
    ("KNN 改进特征 k=15", lambda: KNeighborsClassifier(15), X3, X3te, False),
    ("KNN 改进特征 k=21", lambda: KNeighborsClassifier(21), X3, X3te, False),
    ("ANN 单隐层32 lr0.1 L2 0.01", lambda: AnnWrap(), X3, X3te, True),
    ("集成 KNN(11)+ANN 软投票", lambda: Ensemble(11), X3, X3te, True),
]

print(f"{'方案':<30}{'CV均值':>9}{'CV标准差':>10}{'test':>8}")
best = None
for name, mk, X, Xt, es in cands:
    mean, sd = cv_of(mk, X, es)
    m = mk(); m.fit(X, y)
    acc = accuracy_score(gt, m.predict(Xt))
    print(f"{name:<30}{mean:>9.4f}{sd:>10.4f}{acc:>8.4f}")
    if best is None or mean > best[1]:
        best = (name, mean, acc)
print("\nCV 最优方案:", best[0], "CV=%.4f" % best[1], "test=%.4f" % best[2])

