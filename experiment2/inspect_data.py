# -*- coding: utf-8 -*-
"""逐列体检：查看 train / test 每列的取值分布、缺失、异常。"""
import os
from pathlib import Path
import pandas as pd
import numpy as np

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 100)

base = os.environ.get("DATA_ANALYSIS_EXP2_ROOT", str(Path(__file__).resolve().parent))
train = pd.read_csv(base + "/titanic_student_train_polluted (1).csv")
test = pd.read_csv(base + "/titanic_student_test_polluted (1).csv")
gt = pd.read_csv(base + "/titanic_teacher_test_ground_truth.csv")

for name, df in [("TRAIN", train), ("TEST", test)]:
    print("=" * 70)
    print(name, "shape:", df.shape)
    print("-" * 70)
    print("dtypes:\n", df.dtypes)
    print("-" * 70)
    print("缺失统计:\n", df.isna().sum())
    print("-" * 70)
    for col in df.columns:
        vals = df[col]
        if vals.dtype == object:
            vc = vals.value_counts(dropna=False)
            print(f"[{col}] 类别取值 (n={vc.shape[0]}):")
            print(vc.head(25).to_string())
        else:
            desc = vals.describe()
            print(f"[{col}] 数值: min={desc['min']}, max={desc['max']}, mean={desc['mean']:.3f}, "
                  f"median={desc['50%']}, n_unique={vals.nunique()}")
            # 可疑极端值
            nun = vals.dropna()
            if len(nun):
                q1, q3 = nun.quantile([0.25, 0.75])
                iqr = q3 - q1
                out = nun[(nun < q1 - 3 * iqr) | (nun > q3 + 3 * iqr)]
                if len(out):
                    print("   极端离群(3*IQR):", sorted(out.unique())[:20])
    print()

print("=" * 70)
print("GROUND TRUTH shape:", gt.shape, " 分布:\n", gt.iloc[:, 0].value_counts())


