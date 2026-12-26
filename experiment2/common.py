# -*- coding: utf-8 -*-
"""公共模块：数据清洗、特征工程、手写神经网络。所有实验脚本共用，保证口径一致。"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

BASE = os.environ.get("DATA_ANALYSIS_EXP2_ROOT", str(Path(__file__).resolve().parent))
SEED = 42

SEX_MAP = {"male": "male", "m": "male", "man": "male", "female": "female", "f": "female", "woman": "female"}
EMB_MAP = {"S": "S", "SOUTHAMPTON": "S", "C": "C", "CHERBOURG": "C", "Q": "Q", "QUEENSTOWN": "Q"}
PC_MAP = {"1": 1, "2": 2, "3": 3, "FIRST": 1, "SECOND": 2, "THIRD": 3}


def clean(df):
    d = df.copy()
    for c in ["Pclass", "Sex", "Embarked"]:
        d[c] = d[c].astype(str).str.strip()
    d["Sex"] = d["Sex"].str.lower().map(SEX_MAP)
    d["Embarked"] = d["Embarked"].str.upper().map(EMB_MAP)
    d["Pclass"] = d["Pclass"].str.upper().map(PC_MAP)
    d["AgeMissing"] = (d["Age"].isna() | (~d["Age"].between(0, 100))).astype(int)
    d.loc[~d["Age"].between(0, 100), "Age"] = np.nan
    d.loc[~d["SibSp"].between(0, 10), "SibSp"] = np.nan
    d.loc[~d["Parch"].between(0, 10), "Parch"] = np.nan
    d.loc[~d["Fare"].between(0, 600), "Fare"] = np.nan
    return d


def load_clean():
    """返回清洗 + 填补后的 train / test（填补参数只用 train 统计）。"""
    tr = clean(pd.read_csv(BASE + "/titanic_student_train_polluted (1).csv"))
    te = clean(pd.read_csv(BASE + "/titanic_student_test_polluted (1).csv"))
    gt = pd.read_csv(BASE + "/titanic_teacher_test_ground_truth.csv")["Survived"].values

    tr["Pclass"] = tr["Pclass"].fillna(tr["Pclass"].mode()[0]).astype(int)
    te["Pclass"] = te["Pclass"].fillna(tr["Pclass"].mode()[0]).astype(int)

    age_med = tr.groupby(["Sex", "Pclass"])["Age"].median()      # 年龄：性别×舱位组中位数
    fare_med = tr.groupby("Pclass")["Fare"].median()
    for d in (tr, te):
        key = pd.MultiIndex.from_arrays([d["Sex"], d["Pclass"]])
        d["Age"] = d["Age"].fillna(pd.Series(age_med.reindex(key).values, index=d.index))
        d["Age"] = d["Age"].fillna(tr["Age"].median())
        d["Fare"] = d["Fare"].fillna(d["Pclass"].map(fare_med))
        d["SibSp"] = d["SibSp"].fillna(0).astype(int)
        d["Parch"] = d["Parch"].fillna(0).astype(int)
        d["Embarked"] = d["Embarked"].fillna("S")
    return tr, te, gt


STD_COLS = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "FarePerPerson",
            "SexPclass", "AgeBin", "FareLog"]


def features(d, variant=3):
    """variant 0=基线10维；1=+家庭规模；2=+甲板；3=+人均票价/性别×舱位/年龄缺失；4=+年龄分箱/票价log"""
    f = pd.DataFrame(index=d.index)
    f["Pclass"] = d["Pclass"]; f["Age"] = d["Age"]; f["SibSp"] = d["SibSp"]
    f["Parch"] = d["Parch"]; f["Fare"] = d["Fare"]
    f["Sex_f"] = (d["Sex"] == "female").astype(int)
    f["HasCabin"] = d["Cabin"].notna().astype(int)
    for p in ["S", "C", "Q"]:
        f["Emb_" + p] = (d["Embarked"] == p).astype(int)
    fam = d["SibSp"] + d["Parch"] + 1
    if variant >= 1:
        f["FamilySize"] = fam
        f["IsAlone"] = (fam == 1).astype(int)
    if variant >= 2:
        deck = d["Cabin"].astype(str).str[0].where(d["Cabin"].notna(), "M")
        for l in ["A", "B", "C", "D", "E", "F", "G"]:
            f["Deck_" + l] = (deck == l).astype(int)
    if variant >= 3:
        f["FarePerPerson"] = d["Fare"] / fam.clip(lower=1)
        f["SexPclass"] = f["Sex_f"] * d["Pclass"]
        f["AgeMissing"] = d["AgeMissing"]
    if variant >= 4:
        f["AgeBin"] = pd.cut(d["Age"], [0, 12, 18, 30, 45, 60, 100], labels=False)
        f["FareLog"] = np.log1p(d["Fare"])
    return f


def matrices(variant=3):
    """标准化后的训练/测试矩阵（μ、σ 取自 train）。"""
    tr, te, gt = load_clean()
    f_tr, f_te = features(tr, variant), features(te, variant)
    cols = list(f_tr.columns)
    std = [c for c in cols if c in STD_COLS]
    Xtr, Xte = f_tr.astype(float).copy(), f_te.astype(float).copy()
    mu, sd = Xtr[std].mean(), Xtr[std].std().replace(0, 1)
    Xtr[std] = (Xtr[std] - mu) / sd
    Xte[std] = (Xte[std] - mu) / sd
    return (Xtr[cols].values, Xte[cols].values, tr["Survived"].values.astype(float),
            gt.astype(float), cols)


# ---------------- 手写神经网络 ----------------
class MLP:
    """通用层数全连接网络，He 初始化，隐藏层 ReLU，输出 Sigmoid。"""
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

    def proba(self, X): return self.forward(X)[0].ravel()

    def predict(self, X): return (self.proba(X) >= 0.5).astype(int)


def bce(p, y, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def train(Xtr, ytr, hidden=(32,), lr=0.1, epochs=400, batch=32, l2=0.01,
          Xval=None, yval=None, patience=40, seed=SEED, record=False):
    """mini-batch 训练；若给 Xval 则按验证损失早停（回滚到最优权重）。record=True 返回逐轮训练损失。"""
    net = MLP([Xtr.shape[1], *hidden, 1], seed=seed)
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    best, best_state, wait = np.inf, None, 0
    losses = []
    for ep in range(epochs):
        idx = rng.permutation(n)
        ep_loss = 0.0
        for s in range(0, n, batch):
            b = idx[s:s + batch]
            _, acts = net.forward(Xtr[b])
            ep_loss += bce(acts[-1], ytr[b].reshape(-1, 1)) * len(b)
            dW, db = net.backward(acts, ytr[b])
            for i in range(len(dW)):
                if l2:
                    dW[i] = dW[i] + l2 * net.W[i]
                net.W[i] -= lr * dW[i]
                net.b[i] -= lr * db[i]
        losses.append(ep_loss / n)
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
    return (net, losses) if record else net


