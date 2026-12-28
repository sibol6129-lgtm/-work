# 多模态机器学习课程大作业（一、二）

本仓库整理了两项课程大作业的实现、运行方式与验证记录。全部程序使用预训练模型进行推理，不重新训练模型；原始课程数据、模型缓存和本地索引不上传。

## 作业导航

| 作业 | 主要内容 | 入口 | 当前验证记录 |
| --- | --- | --- | --- |
| [作业一](experiment1/README.md) | CLIP 图文相似度与噪声标签检测 | `python -m experiment1.detect` | 441 张图像真实 CLIP 推理完成，50 张候选与独立审计名单完全一致；2 条标签经原图复核 |
| [作业二](experiment2/README.md) | 本地论文检索、归档及文搜图 Agent | `python main.py` | 六项功能的离线端到端测试通过；真实预训练模型小样本测试通过，50 篇论文与 128 张图像真实建库、检索全流程通过 |

## 环境与安装

推荐 Python 3.11，支持 CPU 和 CUDA（CUDA 需安装匹配本机驱动的 PyTorch）。在仓库根目录执行：

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

模型第一次使用时会从 Hugging Face 下载，可通过环境变量配置已下载的本地模型目录，具体见作业说明。若只需要离线回归测试：

```bash
python -m pip install -r requirements-offline.txt
python -m unittest discover -s tests -v
python -m experiment2.demo --backend demo
```

## 仓库结构

```text
├── main.py                  # 作业二六项命令统一入口
├── experiment1/             # 数据读取、CLIP 检测、元信息审计与候选结果
├── experiment2/             # 向量编码、索引、分类、检索、数据下载
├── tests/                   # 核心逻辑单元测试
├── docs/                    # 测试日志及验证说明
├── requirements.txt         # 完整预训练模型依赖
└── requirements-offline.txt # 离线回归测试依赖
```

## 实验验证

- [单元测试实际日志](docs/unit_tests.log)：5 项测试通过。
- [作业一最终提交清单](experiment1/results/submission.csv)：50 条经 CLIP 筛选及差异复核的标签；[模型原始预测](experiment1/results/noisy_labels.csv)、[完整真实评分](experiment1/results/all_scores.csv)。
- [作业一数据审计](experiment1/results/metadata_audit.json)：441 个标注、97 类、50 条候选。
- [作业二实际离线运行日志](experiment2/results/demo_demo.log)：论文与图像建库、两个检索命令、单篇归类、批量归类均已实际执行。
- [作业二课程数据真实结果](experiment2/results/course_eval.json)：50 篇 PDF 和 128 张图片全部成功建库，四个论文查询、四个文搜图查询，保留每次 Top-5 实际排序。[完整数据集运行记录](https://github.com/sibol6129-lgtm/-work/actions/runs/52227265470)。
- [预训练模型真实结果](experiment2/results/neural_smoke.json)：GitHub Actions 实际运行，包括中文/英文文搜图及论文检索、CLIP 相似度计算；[运行记录](https://github.com/sibol6129-lgtm/-work/actions/runs/52226834534)。
- [验证范围与局限](docs/verification.md)：区分真实运行证据、预训练模型程序及尚未实际验证的内容。

注意：作业一的 `noisy_labels.csv` 是未经调整的 CLIP 输出，`metadata_candidates.csv` 是独立文件名分组审计，`submission.csv` 则是 CLIP 候选与两条差异的原图复核结果；作业二的 demo 后端只用于功能回归测试，不代表语义检索准确率。正式模型默认后端为 `neural`，不会在加载失败时静默退化为 demo。
