# 实验三：长尾图像分类

主要入口：`run_experiment.py`；`extract_*.py` 提取冻结视觉骨干特征，`optimize_macro_f1.py` 和 `finalize_optimization.py` 执行验证选型与最终集成，`validate_submission.py` 检查提交格式。类别名称映射保存在 `classes.csv`。

依赖版本见 `requirements.txt`。训练/测试图片、标签表和预训练权重未上传；运行前需按脚本要求配置本地课程数据及模型缓存目录。公开比例约束仅适用于本实验题目给出的类别总量设定。
