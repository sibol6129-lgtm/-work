# 作业一：基于 CLIP 的图像噪声标签检测

## 1. 任务与数据

在课程给定的 441 张图像和标注中，有 50 张图像的类别标注错误。任务是利用预训练多模态模型识别错误标注，给出图像文件名及修正类别。原始数据以课程 ZIP 为准，不需要解压，也不上传课程原图。

## 2. 方法

采用预训练 `sentence-transformers/clip-ViT-B-32` 的视觉与文本双编码器。以标注表中 97 个类别构建候选类别集合，对每类名称及同义词生成多个英文提示（例如 `a photo of a ...`、`a close-up photo of a ...`），计算并平均归一化后的文本向量。对图像批量编码并归一化，使用余弦相似度计算图像与所有类别的匹配程度。

设图像向量为 `v_i`，类别文本原型为 `t_c`，原标注为 `y_i`。对每张图计算：

```text
s(i,c) = v_i · t_c
c*(i)  = argmax_{c != y_i} s(i,c)
d(i)   = s(i,c*(i)) - s(i,y_i)
```

`d(i)` 越大，表示另一类别相对于原标签更符合图像。依据课程给定的噪声数量，将全部图像按该分数降序排列，取前 50 张，输出最佳非原标注类别。保留所有图像评分以便复核。由于 CLIP 零样本识别可能混淆细粒度类别，尤其是相似动物或器物，模型建议需要核查，不能把排序直接等同于真实标签。

```mermaid
flowchart LR
 A[图像] --> B[CLIP视觉编码器]
 C[97类文本提示] --> D[CLIP文本编码器]
 B --> E[归一化与余弦相似度]
 D --> E
 E --> F[替代类与原标注差值]
 F --> G[排序Top 50]
 G --> H[文件名和修正标签]
```

## 3. 正式推理

在仓库根目录安装 `requirements.txt` 后，把课程发布的 ZIP 放在本地 `data/` 下（也可传入自己的路径）：

```bash
python -m experiment1.detect --archive "data/Experiment1(1).zip" --device auto --top-k 50 --batch-size 16
```

已解压的数据可传 `--annotations <JSON文件> --images <图片目录>`。显存不足时调小 `--batch-size`，无 GPU 时使用 `--device cpu`。`MM_CLIP_MODEL` 可指向兼容的本地 SentenceTransformer CLIP 模型。

正式脚本生成：

- `results/noisy_labels.csv`：50 个文件名与模型推荐的修正类别。
- `results/all_scores.csv`：441 张图像完整评分、原标注、替代类别、差值。
- `results/clip_summary.json`：模型名、图像数量、Top-K 阈值、与独立审计结果的一致情况。

## 4. 独立的数据一致性审计（已运行）

由于课程数据中的文件名具有 ImageNet 类别前缀（同一 WNID 对应同一类别），额外使用同前缀文件的最常见标注作为独立参照，以便发现模型可能漏检的样本。此方法只利用文件名及标注，不使用图像像素，**不能代替所要求的 CLIP 实验**。

| 统计量 | 实际值 |
| --- | ---: |
| 图像及标注数量 | 441 |
| 标注类别数 | 97 |
| 唯一前缀数 | 97 |
| 同组存在不一致标注的前缀数 | 44 |
| 推断疑似错误标注数 | 50 |

- [50 条候选清单](results/metadata_candidates.csv)：`true_label` 字段是分组推断标签，非官方真值或模型预测。
- [候选明细](results/metadata_audit_details.csv)：原标注、推断标签、组内投票数及多数性。
- [审计统计](results/metadata_audit.json)：完整真实统计。

复现：

```bash
python -m experiment1.detect --archive "data/Experiment1(1).zip" --mode audit
```

一个前缀 `n01753488` 只有 2/4 的类别票数，其余两个不同标注各一票；虽为唯一最高频标签但不是严格多数，需重点复核。没有独立官方真值，因此不报告准确率。远程 GitHub Actions 已实际加载 CLIP 并验证图文相似度计算（[真实日志](../experiment2/results/neural_smoke.json)）。红色色块样例在原始 CLIP 提示集中的蓝色得分略高，说明零样本模型存在混淆。因完整课程数据在本地且本地环境未安装 PyTorch，441 张图的正式 CLIP 输出尚未生成；请成功完成正式推理后提交生成的三份结果文件。
