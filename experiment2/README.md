# 作业二：本地多模态语义检索与文件管理 Agent

## 1. 功能与设计

面向本地 PDF 论文和图片，提供论文语义建库、按页定位的自然语言检索、论文自动分类和移动、图像建库、文本检索图像等功能。无需训练模型、不依赖付费 API 或在线向量数据库，首次模型下载后可使用本地缓存。

```mermaid
flowchart TD
 A[PDF论文] --> B[逐页解析与重叠分块]
 B --> C[多语言MiniLM文本编码]
 D[图像] --> E[CLIP视觉编码]
 C --> F[(SQLite向量索引)]
 E --> F
 G[自然语言查询] --> H[对应文本编码器]
 H --> I[余弦相似度与Top-K]
 F --> I
 I --> J[论文路径、页码及片段 / 图片路径]
 B --> K[主题描述与文档向量匹配]
 K --> L[主题目录归档并更新索引]
```

| 模块 | 实现 |
| --- | --- |
| PDF 文本抽取 | pypdf，逐页保留页码；650 字符窗口，100 字符重叠 |
| 文本模型 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| 图像模型 | `sentence-transformers/clip-ViT-B-32` |
| 文搜图文本模型 | `sentence-transformers/clip-ViT-B-32-multilingual-v1`，对齐 CLIP 图像向量空间 |
| 向量索引 | SQLite 持久化、归一化 float32 向量、精确余弦相似度；按文件聚合 |
| 文档分类 | 主题描述与文档前若干分块的平均语义向量比较，按最高相似度分类 |
| 文件保护 | 预演、重名自动编号、不覆盖已有文件、移动后更新索引 |

## 2. 准备测试数据

`papers.tsv` 保存课程要求的 50 篇论文 ID 和题名。下载脚本将论文与 COCO128 的 128 张图像下载到本地，检测 PDF/ZIP 文件头及图像数量。若课程已给数据，可直接使用本地文件夹。

```bash
python -m experiment2.download_data --output data/experiment2
```

小规模联调可使用 `--limit-papers 3`；离线时直接指定已有数据路径。下载失败会列出失败项并返回非零状态。数据版权归原作者，仅保留下载脚本和清单，不上传文件。

## 3. 六项命令

从仓库根目录执行（默认 `neural` 后端）：

```bash
python main.py index_papers data/experiment2/papers
python main.py index_images data/experiment2/images
python main.py search_paper "transformer attention mechanism" --top-k 5
python main.py search_image "a dog on the grass" --top-k 5
python main.py search_image "一只狗在草地上" --top-k 5
python main.py search_paper "diffusion models" --files-only
python main.py add_paper data/incoming/example.pdf --topics "CV,NLP,RL" --dry-run
python main.py add_paper data/incoming/example.pdf --topics "CV,NLP,RL"
python main.py organize_papers data/to_sort --topics "CV,NLP,RL" --dry-run
python main.py organize_papers data/to_sort --topics "CV,NLP,RL"
```

`example.pdf` 和 `to_sort` 是示例路径，请先复制实际 PDF 到这些位置。归档操作会真正移动原文件，建议先执行 `--dry-run` 并在副本上练习。`--files-only` 仅返回匹配文件路径。常用全局参数放在子命令之前，如 `python main.py --device cpu --db .local_index/demo.sqlite3 search_paper "attention"`。

SQLite 默认存放在 `.local_index/index.sqlite3`，按照后端与模型区分索引，避免不同向量空间混用；重复建库跳过未修改文件，搜索时过滤不存在的路径。扫描版 PDF 需要先 OCR。机器使用本地模型时可设置 `MM_TEXT_MODEL`、`MM_CLIP_MODEL`、`MM_CLIP_QUERY_MODEL`（需要兼容模型和相应对齐空间）。

## 4. 实际运行记录

### 4.1 真实预训练模型小样本

GitHub Actions 的 [实际运行](https://github.com/sibol6129-lgtm/-work/actions/runs/52226834534) 已成功安装 PyTorch 并下载全部三个预训练模型，执行 `python -m experiment2.neural_smoke --device cpu`。生成 3 篇 PDF、3 张几何图像，真实编码和余弦检索结果如下：

| 查询或操作 | Top-1 / 结果 | 余弦相似度 |
| --- | --- | ---: |
| transformer attention language model | paper_b.pdf，第 2 页 | 0.8102 |
| a red square | sample_1.png | 0.3175 |
| 红色方块 | sample_1.png | 0.2892 |
| 自动分类 | paper_a → CV，paper_b → NLP，paper_c → RL | — |

[真实结构化输出](results/neural_smoke.json) 来自上述运行日志（并非合成数值）。该次测试不包含课程正式数据，也不构成准确率评估。

### 4.2 离线回归

```bash
python -m pip install -r requirements-offline.txt
python -m experiment2.demo --backend demo
```

测试自动创建 3 篇含正文的 PDF、3 张几何色块图像和临时 SQLite，逐条调用统一命令行，并验证：

| 功能 | 实际离线结果 |
| --- | --- |
| 论文建库与增量更新 | 3 篇成功，重复执行 3 篇均跳过 |
| 论文语义接口 | `paper_b.pdf` 第 2 页返回第一位，支持只输出路径 |
| 图像建库与文搜图接口 | 3 张成功，`red square` 返回 `sample_1.png` |
| 单篇分类与移动 | CV 目录创建成功，重名后缀 `_1`，预演不移动 |
| 批量文件归档 | `CV/paper_a.pdf`、`NLP/paper_b.pdf`、`RL/paper_c.pdf` |
| 移动后检索 | 返回的文件路径均存在 |

[完整日志](results/demo_demo.log) · [结构化测试摘要](results/demo_demo_summary.json)

上述是实际完成的离线回归运行，但使用哈希词频和 RGB 特征而非神经网络；它只证明命令、向量索引、分页及文件操作流程经过测试，不证明预训练模型的真实语义性能。

正式模型端到端联调可运行：

```bash
python -m experiment2.neural_smoke
```

之后按照第 2、3 节运行完整课程数据并保留实际输出。已在 GitHub Actions 完成小样本真实模型验证和完整课程数据集检索（见第 5 节）；实验保留实际日志，不虚构准确率或截图。建议人工核查多种语义查询：英文/中文、同义改写、具体视觉场景，并保留真实排序和误检分析。对模型设置相同的索引和查询编码器，避免不同向量空间直接比较。

## 5. 完整课程数据实测

在 GitHub Actions [实际运行 #52227265470](https://github.com/sibol6129-lgtm/-work/actions/runs/52227265470) 中，成功下载课程清单的 50 篇 arXiv PDF 与 COCO128 128 张图像（下载失败 0），实际执行预训练模型语义编码、SQLite 建库和中英文查询。

| 数据 | 下载数 | 成功索引数 | 失败数 |
| --- | ---: | ---: | ---: |
| PDF 论文 | 50 | 50 | 0 |
| COCO128 图片 | 128 | 128 | 0 |

### 论文检索（Top-1，实际模型输出）

| 查询 | 文件名与页码 | 余弦相似度 |
| --- | --- | ---: |
| vision-language alignment and contrastive learning | 2311.06242_Florence-2.pdf（第 3 页） | 0.7194 |
| transformer attention mechanism | 2508.10104_DINOv3.pdf（第 53 页） | 0.7331 |
| diffusion models | 2212.09748_Scalable_Diffusion_Models_with_Transformers.pdf（第 4 页） | 0.7702 |
| 多模态语义对齐 | 2005.14165_Language_Models_are_Few-Shot_Learners.pdf（第 29 页） | 0.5503 |

### 文本检索图片（Top-1，实际模型输出）

| 查询 | 文件名 | 余弦相似度 |
| --- | --- | ---: |
| a dog on the grass | 000000000307.jpg | 0.2952 |
| a person riding a bicycle | 000000000086.jpg | 0.2849 |
| 一辆汽车 | 000000000650.jpg | 0.2462 |
| a dining table | 000000000196.jpg | 0.2660 |

[完整 Top-5 输出与建库统计](results/course_eval.json) · [实际下载日志](results/course_download.log) · [GitHub Actions 原始运行](https://github.com/sibol6129-lgtm/-work/actions/runs/52227265470)

结果分析：`diffusion models` 检索得到主题明确相关的 Scalable Diffusion Models with Transformers，说明语义索引保留了内容与页定位；`transformer attention mechanism` 返回 DINOv3 中的匹配细节，体现按分块检索而非仅题名匹配。较宽泛的中文“多模态语义对齐”却将 GPT-3 论文排为第一，说明跨语言或宽泛语义存在误召回，不能将余弦相似度直接当作命中率。图像查询的 Top-1 文件名及分数由模型真实计算，尚无人工逐张的查询相关性标注，不报告准确率。小样本归档测试确认分类、文件移动、索引更新、重名保护等逻辑，完整公开数据集测试聚焦论文与图像索引及查询，不擅自移动原始课程论文。

复现完整测试：

```bash
python -m experiment2.download_data --output data/experiment2
python -m experiment2.course_eval --data data/experiment2 --device auto
```
