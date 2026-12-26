# -*- coding: utf-8 -*-
"""特征与超参探索：只用 train 的 5 折交叉验证做选择，test 仅用于最终确认一次。"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

BASE = os.environ.get("DATA_ANALYSIS_EXP2_ROOT", str(Path(__file__).resolve().parent))
train_raw = pd.read_csv(BASE + "/titanic_student_train_polluted (1).csv")
test_raw = pd.read_csv(BASE + "/titanic_student_test_polluted (1).csv")
gt = pd.read_csv(BASE + "/titanic_teacher_test_ground_truth.csv")["Survived"].values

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
    d["AgeMissing"] = d["Age"].isna() | (~d["Age"].between(0, 100))
    d.loc[~d["Age"].between(0, 100), "Age"] = np.nan
    d.loc[~d["SibSp"].between(0, 10), "SibSp"] = np.nan
    d.loc[~d["Parch"].between(0, 10), "Parch"] = np.nan
    d.loc[~d["Fare"].between(0, 600), "Fare"] = np.nan
    return d

tr, te = clean(train_raw), clean(test_raw)
tr["Pclass"] = tr["Pclass"].fillna(tr["Pclass"].mode()[0])
te["Pclass"] = te["Pclass"].fillna(tr["Pclass"].mode()[0])
tr["Pclass"] = tr["Pclass"].astype(int); te["Pclass"] = te["Pclass"].astype(int)

# 年龄用 (Sex, Pclass) 组中位数；票费用 Pclass 组中位数
age_med = tr.groupby(["Sex", "Pclass"])["Age"].median()
fare_med = tr.groupby("Pclass")["Fare"].median()
for d in (tr, te):
    key = pd.MultiIndex.from_arrays([d["Sex"], d["Pclass"]])
    d["Age"] = d["Age"].fillna(pd.Series(age_med.reindex(key).values, index=d.index))
    d["Age"] = d["Age"].fillna(tr["Age"].median())
    d["Fare"] = d["Fare"].fillna(d["Pclass"].map(fare_med))
    d["SibSp"] = d["SibSp"].fillna(0).astype(int)
    d["Parch"] = d["Parch"].fillna(0).astype(int)
    d["Embarked"] = d["Embarked"].fillna("S")

y = tr["Survived"].values
cv = StratifiedKFold(5, shuffle=True, random_state=42)

def features(d, variant):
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
        f["AgeMissing"] = d["AgeMissing"].astype(int)
    if variant >= 4:
        f["AgeBin"] = pd.cut(d["Age"], [0, 12, 18, 30, 45, 60, 100], labels=False)
        f["FareLog"] = np.log1p(d["Fare"])
    return f

STD = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "FarePerPerson", "SexPclass", "AgeBin", "FareLog"]

def prep(f_tr, f_te):
    cols = [c for c in f_tr.columns]
    std = [c for c in cols if c in STD]
    Xtr, Xte = f_tr.copy().astype(float), f_te.copy().astype(float)
    mu, sd = Xtr[std].mean(), Xtr[std].std().replace(0, 1)
    Xtr[std] = (Xtr[std] - mu) / sd
    Xte[std] = (Xte[std] - mu) / sd
    return Xtr[cols].values, Xte[cols].values

print("变体  特征数  CV准确率(5折)  最优k   说明")
results = {}
for variant, desc in [(0, "基线(现在用的)"), (1, "+家庭规模/是否独行"), (2, "+甲板Deck"), (3, "+人均票价/性别×舱位/年龄缺失标记"), (4, "+年龄分箱/票价log")]:
    f_tr, f_te = features(tr, variant), features(te, variant)
    Xtr, Xte = prep(f_tr, f_te)
    best = (0, 0, 0)
    for k in [3, 5, 7, 9, 11, 13, 15, 17, 21, 25]:
        for w in ["uniform", "distance"]:
            sc = cross_val_score(KNeighborsClassifier(k, weights=w), Xtr, y, cv=cv, scoring="accuracy").mean()
            if sc > best[1]:
                best = (k, sc, w)
    lr_sc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), Xtr, y, cv=cv).mean()
    results[variant] = (Xtr, Xte, best)
    print(f"  {variant}    {Xtr.shape[1]:>3}    {best[1]:.4f} (k={best[0]},{best[2]})   LR CV={lr_sc:.4f}  {desc}")


