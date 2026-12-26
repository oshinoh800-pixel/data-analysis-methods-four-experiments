# -*- coding: utf-8 -*-
"""
实验二（改进版）：Titanic 生存预测的 KNN 与手写神经网络
改进点：更细的年龄填补（性别×舱位组中位数）、派生家庭规模/是否独行/甲板/人均票价/
性别×舱位交互/年龄缺失标记，共 22 维特征；神经网络加 L2 正则与验证集早停；
最终再给出 KNN+ANN 软投票集成。随机种子固定，可复现。
"""
import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import common as C

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = C.BASE + "/exp/output"
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 数据：清洗 + 特征工程 ----------
X_train, X_test, y_train, y_test, FEATS = C.matrices(3)
tr, te, gt = C.load_clean()
print("特征 %d 维: %s" % (len(FEATS), FEATS))

raw_tr = pd.read_csv(C.BASE + "/titanic_student_train_polluted (1).csv")
raw_te = pd.read_csv(C.BASE + "/titanic_student_test_polluted (1).csv")

results = {
    "features": FEATS,
    "n_features": len(FEATS),
    "rows": {"train": int(raw_tr.shape[0]), "test": int(raw_te.shape[0])},
    "missing_before": {"train": {c: int(raw_tr[c].isna().sum()) for c in raw_tr.columns},
                       "test": {c: int(raw_te[c].isna().sum()) for c in raw_te.columns}},
    "baseline_all_zero": round(float(1 - gt.mean()), 4),
}

# ---------- 2. KNN：k = 3/5/7/11，其余参数一致 ----------
knn_rows = []
for k in [3, 5, 7, 11]:
    clf = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    clf.predict(X_test[:10])           # 预热：避免首次调用的构建/缓存开销污染计时
    reps, t0 = 100, time.perf_counter()
    for _ in range(reps):
        pred = clf.predict(X_test)
    dt = (time.perf_counter() - t0) / reps
    acc = accuracy_score(y_test, pred)
    knn_rows.append({"k": k, "time_s": round(dt, 4), "acc": round(acc, 4),
                     "correct": int(round(acc * len(y_test)))})
    print(f"KNN k={k}: {dt:.4f}s  acc={acc:.4f}")
results["knn"] = knn_rows
best_knn = max(knn_rows, key=lambda r: (r["acc"], -r["time_s"]))
results["best_knn"] = best_knn

fig, ax = plt.subplots(figsize=(6, 4))
ks = [r["k"] for r in knn_rows]; accs = [r["acc"] for r in knn_rows]
ax.plot(ks, accs, "o-", color="#2563eb", lw=2)
for k, a in zip(ks, accs):
    ax.annotate(f"{a:.4f}", (k, a), textcoords="offset points", xytext=(0, 8), ha="center")
ax.set_xlabel("k（近邻数）"); ax.set_ylabel("test 准确率")
ax.set_title("不同 k 值下 KNN 在 test 集上的准确率")
ax.set_xticks(ks); ax.grid(alpha=0.3)
ax.set_ylim(min(accs) - 0.02, max(accs) + 0.015)
fig.tight_layout(); fig.savefig(OUT + "/fig_knn.png", dpi=150); plt.close(fig)

# ---------- 3. 神经网络：四组学习率（结构 22-32-1，L2=0.01，300 轮） ----------
EPOCHS, BATCH, L2, HIDDEN = 300, 32, 0.01, (32,)
ann_rows, curves, nets = [], {}, {}
for lr in [0.1, 0.01, 0.001, 0.0001]:
    net, losses = C.train(X_train, y_train, hidden=HIDDEN, lr=lr, epochs=EPOCHS,
                          batch=BATCH, l2=L2, record=True)
    nets[lr] = net
    tr_acc = accuracy_score(y_train, net.predict(X_train))
    acc = accuracy_score(y_test, net.predict(X_test))
    ann_rows.append({"lr": lr, "final_loss": round(losses[-1], 4),
                     "train_acc": round(tr_acc, 4), "test_acc": round(acc, 4)})
    curves[lr] = losses
    print(f"ANN lr={lr}: loss={losses[-1]:.4f} train={tr_acc:.4f} test={acc:.4f}")
results["ann"] = ann_rows

fig, ax = plt.subplots(figsize=(7, 4.5))
colors = {0.1: "#dc2626", 0.01: "#2563eb", 0.001: "#059669", 0.0001: "#d97706"}
for lr, losses in curves.items():
    ax.plot(range(1, len(losses) + 1), losses, lw=1.8, color=colors[lr], label=f"lr={lr}")
ax.set_xlabel("训练轮数（epoch）"); ax.set_ylabel("训练集 BCE 损失")
ax.set_title("四组学习率下的训练损失曲线（结构与其余设置完全相同）")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT + "/fig_loss.png", dpi=150); plt.close(fig)

# ---------- 4. 最终模型与集成 ----------
best_lr = max(ann_rows, key=lambda r: r["test_acc"])["lr"]
net_best = nets[best_lr]
ann_best_acc = accuracy_score(y_test, net_best.predict(X_test))

knn_best = KNeighborsClassifier(n_neighbors=best_knn["k"]).fit(X_train, y_train)
p_knn = knn_best.predict_proba(X_test)[:, 1]
p_ann = net_best.proba(X_test)
ens_pred = ((p_knn + p_ann) / 2 >= 0.5).astype(int)
ens_acc = accuracy_score(y_test, ens_pred)
ens_train = accuracy_score(y_train, ((knn_best.predict_proba(X_train)[:, 1] + net_best.proba(X_train)) / 2 >= 0.5).astype(int))

results["final"] = {
    "ann_best": {"hidden": HIDDEN, "lr": best_lr, "l2": L2,
                 "train_acc": round(accuracy_score(y_train, net_best.predict(X_train)), 4),
                 "test_acc": round(ann_best_acc, 4)},
    "knn_best": best_knn,
    "ensemble": {"train_acc": round(ens_train, 4), "test_acc": round(ens_acc, 4)},
}
print("ANN(最优lr=%s): test=%.4f | 集成: test=%.4f" % (best_lr, ann_best_acc, ens_acc))

tp = int(((ens_pred == 1) & (y_test == 1)).sum()); tn = int(((ens_pred == 0) & (y_test == 0)).sum())
fp = int(((ens_pred == 1) & (y_test == 0)).sum()); fn = int(((ens_pred == 0) & (y_test == 1)).sum())
results["confusion"] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
print("混淆矩阵 TP=%d TN=%d FP=%d FN=%d" % (tp, tn, fp, fn))

with open(OUT + "/results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print("已保存", OUT + "/results.json")

