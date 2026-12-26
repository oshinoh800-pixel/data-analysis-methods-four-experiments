# -*- coding: utf-8 -*-
"""统一口径评估：所有方案都用正式流程的超参数（ANN 300 轮、L2=0.01、lr=0.1）。
train 上做 5×5 重复分层交叉验证，test 各评一次，结果写入 output/cv_summary.json。
"""
import json
import numpy as np
from common import matrices, train, SEED
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score

X, Xte, y, gt, cols = matrices(3)
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
splits = list(rskf.split(X, y))
LR, L2, HID, EP = 0.1, 0.01, (32,), 300


def fit_ann(Xtr, ytr):
    return train(Xtr, ytr, hidden=HID, lr=LR, l2=L2, epochs=EP)


def cv_knn(k):
    accs = []
    for tri, vai in splits:
        m = KNeighborsClassifier(k).fit(X[tri], y[tri])
        accs.append(accuracy_score(y[vai], m.predict(X[vai])))
    return float(np.mean(accs)), float(np.std(accs))


def cv_ann_and_ens():
    """同一折内只训练一次网络，同时得到 ANN 与集成的 CV 分数。"""
    a_ann, a_ens = [], []
    for tri, vai in splits:
        knn = KNeighborsClassifier(11).fit(X[tri], y[tri])
        net = fit_ann(X[tri], y[tri])
        a_ann.append(accuracy_score(y[vai], net.predict(X[vai])))
        p = (knn.predict_proba(X[vai])[:, 1] + net.proba(X[vai])) / 2
        a_ens.append(accuracy_score(y[vai], (p >= 0.5).astype(int)))
    return (float(np.mean(a_ann)), float(np.std(a_ann)),
            float(np.mean(a_ens)), float(np.std(a_ens)))


out = {"seed": SEED, "ann": {"hidden": list(HID), "lr": LR, "l2": L2, "epochs": EP}}

for k in [3, 5, 7, 11]:
    mean, sd = cv_knn(k)
    m = KNeighborsClassifier(k).fit(X, y)
    acc = accuracy_score(gt, m.predict(Xte))
    out.setdefault("knn", []).append({"k": k, "cv": round(mean, 4), "cv_sd": round(sd, 4),
                                      "test": round(acc, 4)})
    print(f"KNN k={k:<2} CV={mean:.4f}±{sd:.4f}  test={acc:.4f}")

ann_mean, ann_sd, ens_mean, ens_sd = cv_ann_and_ens()
net = fit_ann(X, y)
ann_test = accuracy_score(gt, net.predict(Xte))
knn11 = KNeighborsClassifier(11).fit(X, y)
p = (knn11.predict_proba(Xte)[:, 1] + net.proba(Xte)) / 2
ens_pred = (p >= 0.5).astype(int)
ens_test = accuracy_score(gt, ens_pred)

out["ann"].update({"cv": round(ann_mean, 4), "cv_sd": round(ann_sd, 4), "test": round(ann_test, 4)})
out["ensemble"] = {"cv": round(ens_mean, 4), "cv_sd": round(ens_sd, 4),
                   "test": round(ens_test, 4),
                   "train": round(accuracy_score(y, (knn11.predict_proba(X)[:, 1] + net.proba(X)) / 2 >= 0.5), 4)}
tp = int(((ens_pred == 1) & (gt == 1)).sum()); tn = int(((ens_pred == 0) & (gt == 0)).sum())
fp = int(((ens_pred == 1) & (gt == 0)).sum()); fn = int(((ens_pred == 0) & (gt == 1)).sum())
out["confusion"] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
out["baseline"] = round(float(1 - gt.mean()), 4)

print(f"ANN(32,) lr=0.1 L2=0.01 300轮: CV={ann_mean:.4f}±{ann_sd:.4f}  test={ann_test:.4f}")
print(f"集成 KNN(11)+ANN: CV={ens_mean:.4f}±{ens_sd:.4f}  test={ens_test:.4f}")
print(f"混淆矩阵 TP={tp} TN={tn} FP={fp} FN={fn}")

with open("output/cv_summary.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("saved output/cv_summary.json")

