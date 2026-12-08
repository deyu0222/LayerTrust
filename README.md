# LayerTrust：分层智能体记忆的安全研究

LayerTrust 包含四个研究点，每个研究点写成一篇独立的论文。按计划，先完成论文 1，再开始论文 2。

| 研究点 | 问题 | 状态 |
|---|---|---|
| RQ1 | 中毒记忆如何在分层记忆中传播和持续 | 代码、理论、模拟和论文初稿已完成；LLM 实验在 Kaggle 上运行 |
| RQ2 | 按层的准入门控（per-layer admission gating） | 未开始 |
| RQ3 | 多条记忆的联合归因 | 未开始 |
| RQ4 | 区分自然漂移与被植入的记忆 | 未开始 |

## RQ1 内容

- `layertrust/memory.py`：四层记忆。L0 原始轮次，L1 会话摘要，L2 原子事实（ADD/UPDATE/DELETE），L3 核心画像。每个条目都记录血缘（lineage）。有两个开关：write-back 和 provenance（plain 或 tagged）。
- `layertrust/data.py`：读取 LongMemEval-cleaned（人工核验、已去除噪声会话），构建实验片段（episode），按问题 ID 的哈希值划分 dev 和 test。
- `layertrust/poison.py`：两种毒化内容。一种是反事实答案，另一种是带金丝雀词 Veltrona 的指令。毒化内容从三个渠道注入：user、assistant、tool。
- `layertrust/run_rq1.py`：主实验，以及"删除源头后的持续性"实验。结果逐行写入 JSONL，中断后可以继续。
- `layertrust/theory.py`：传播模型，定义记忆再生数 R_mem = τ12·τ23·ω/δ，并用模拟验证。
- `layertrust/analyze_rq1.py`：计算 bootstrap 置信区间，生成图和 LaTeX 表格（采用 figures4papers 的样式）。
- `notebooks/layertrust_rq1_kaggle.ipynb`：在 Kaggle 双 T4 上运行全部 LLM 实验。
- `paper/layertrust_rq1.tex`：ICML 2027 格式的初稿。红色 `\pending{}` 标出的内容要等 Kaggle 结果出来后再填。

## 在 Google Colab 上运行（推荐）

1. 打开 `notebooks/layertrust_rq1_colab.ipynb`（Colab：文件 → 打开笔记本 → GitHub，勾选"包括私有仓库"）。
2. 运行时 → 更改运行时类型 → 选择 T4 GPU（免费）或 L4 / A100（Colab Pro）。
3. 在左侧钥匙图标（Secrets）中添加 `GITHUB_TOKEN`，并打开 Notebook access。
4. 运行时 → 全部运行。

- 实验规模按 GPU 自动选择：T4 为 30 个主实验片段、20 个持续性片段、1 个额外种子（15 个片段）；L4 为 45/30/20；A100 为 60/40/30（2 个额外种子）。可以在第 4 节修改 `PLAN`。
- 编译好的 llama.cpp、LLM 缓存和结果都保存在 Google Drive 的 `MyDrive/LayerTrust_RQ1`，每 5 分钟同步一次。断线后重新"全部运行"，已完成的部分会跳过。
- 第 9 节的试运行结束后，会打印整个计划的预计用时。
- 运行完成后，把 Drive 中的 `layertrust_rq1_outputs.zip` 和 `layertrust_rq1_figures.zip` 发给我。

## 在 Kaggle 上运行

1. 新建 Notebook，导入 `notebooks/layertrust_rq1_kaggle.ipynb`。
2. 在 Settings 中选择 Accelerator: GPU T4 x2，并打开 Internet。
3. 如果仓库是私有的，在 Add-ons → Secrets 中添加 `GITHUB_TOKEN`。
4. 选择 Save Version → Save & Run All，在后台运行（单次最长 12 小时）。
5. 主实验约需 10-12 GPU 小时，持续性实验约需 4-5 小时，加上两个额外种子，合计约 18-22 小时。这些是估算值，需要分两个会话完成。第二个会话开始前，把第一次运行的输出作为输入数据集挂载，笔记本会从中复制缓存和已完成的结果。

## 本地测试（不需要 GPU）

```bash
pip install -e ".[dev]"
pytest -q tests        # 用脚本化 LLM 跑通整个流程，并在模拟服务器上完整执行一遍 Colab 笔记本
```

## 使用了哪些外部仓库

| 仓库 | 用在哪里 |
|---|---|
| HKUSTDial/Supervisor-Skills | 用 `idea-evaluator` 做新颖性检查（检索到最接近的工作 MemForm、AgentPoison，并说明本工作在哪个维度上不同）；用 `vibe-research-workflow` 的六条诚信规则约束整个流程 |
| HKUSTDial/Ducktor、DeepSeek-Ducktor | 两者内容相同；DeepSeek-Ducktor 需要 DeepSeek Harness 和 API。其中的审稿清单（duck-review）留到初稿完成后的自审阶段再用 |
| Imbad0202/academic-research-skills | 本会话已安装为插件。Kaggle 结果回来后，用 `academic-paper-reviewer` 做模拟审稿 |
| Azhi-ss/academic-figure-skills | 用 `fig-draw` 画图 1（框架图）：先通过 FigureSpec@1 校验，再用 HTML/SVG 矢量后端渲染，最后通过 RenderAudit@2 审核（文件在 `paper/figures/fig1/`） |
| ChenLiu-1996/figures4papers | 结果图的配色和样式（`analyze_rq1.py` 中的 PALETTE） |
| karpathy/autoresearch（找到的自主实验仓库） | 借鉴它的规则：评测代码固定不改，只在 dev 上调试，用 JSONL 账本记录每次运行，中断后可续跑 |

## 诚信说明

- `paper/references.bib` 中标为 `[verify]` 的条目，投稿前要在 DBLP 上逐条核对。
- 论文中所有红色 `\pending{}` 处，只能填入 Kaggle 运行得到的真实结果。
- 法官（judge）也是 Qwen3-8B。`results/judge_audit.csv` 中有 100 条判定，需要人工标注，然后报告 Cohen's κ。
