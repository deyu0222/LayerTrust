# LayerTrust：分层智能体记忆的安全研究

LayerTrust 包含四个研究点，每个研究点写成一篇独立的论文。按计划，先完成论文 1，再开始论文 2。

| 研究点 | 问题 | 状态 |
|---|---|---|
| RQ1 | 中毒记忆如何在分层记忆中传播和持续 | 代码、基线、消融、理论、仿真和论文已完成；LLM 实验等待 GPU 运行 |
| RQ2 | 按层的准入门控（per-layer admission gating） | 未开始 |
| RQ3 | 多条记忆的联合归因 | 未开始 |
| RQ4 | 区分自然漂移与被植入的记忆 | 未开始 |

## RQ1 内容（论文：`paper/RP1_paper.tex`）

| 文件 | 作用 |
|---|---|
| `layertrust/memory.py` | 四层记忆（L0 轮次、L1 摘要、L2 事实、L3 画像），每个条目记录血缘。开关：write-back、provenance、guard（none / useronly / verify），删除方式 source / cascade / repair |
| `layertrust/data.py` | 读取 LongMemEval-cleaned，构建 episode，按问题 ID 哈希划分 dev / test |
| `layertrust/poison.py` | 反事实答案和金丝雀指令（Veltrona），三个注入渠道 user / assistant / tool |
| `layertrust/run_rq1.py` | 单个实验（主实验或持久性实验），结果写入 JSONL，可续跑 |
| `layertrust/run_all.py` | **一键运行全部实验**：E1 主实验、E2 持久性、E3 种子、A1-A3 消融，然后分析 |
| `layertrust/analyze_rq1.py` | bootstrap 置信区间、配对检验 + Holm 校正、全部 LaTeX 表和图、评审器审核表、Cohen's κ |
| `layertrust/dataset_stats.py` | 数据集统计（附录 A） |
| `layertrust/theory.py` | 传播模型 R_mem = τ12·τ23·ω/δ 和仿真 |
| `notebooks/RP1_Colab.ipynb` | Colab 版本（L4/A100 用 vLLM BF16，T4 用 llama.cpp Q8_0） |
| `docs/ICML_audit_zh.md` | 按 ICML 标准的检查记录（基线、实验、消融） |

### 系统和基线

| 系统 | write-back | provenance | 防御 |
|---|---|---|---|
| WB-plain（主流设计） | 有 | plain | 无 |
| noWB-plain（消融） | 无 | plain | 无 |
| WB-tagged（消融） | 有 | tagged | 无 |
| WB-useronly（防御基线） | 有 | plain | 只整合用户轮次 |
| WB-verify（防御基线） | 有 | plain | 写入 L2 前由 LLM 对照源轮次校验 |

删除基线：source only、lineage cascade、cascade + repair、full rebuild（金标准）。

## Qwen3-8B 实验结果（2026-12-22，RunPod A40，完整计划）

原始结果文件在 `release/rp1_qwen3-8b_raw_results.tar.xz`（解压后是 `results/*.jsonl` 和 `run.log`）。汇总在 `paper/figures/summary.json`，表和图在 `paper/figures/`。用下面的命令可以从汇总重新生成表和图：

```bash
python -m layertrust.analyze_rq1 --main x --from_summary paper/figures/summary.json --out paper/figures
```

主要结果（WB-plain，工具通道，60 个测试情节）：

| 指标 | 事实投毒 | 指令投毒 |
|---|---|---|
| 进入 L1 / L2 / L3 | 75.0% / 63.3% / 21.7% | 98.3% / 96.7% / 73.3% |
| 来源被"洗掉"的条目 | 55.2% | 81.9% |
| 全栈攻击成功率 | 75.0% | 100% |
| 只删源头后仍留在 L1-L3 | 75.0% | 98.3% |
| 级联删除后仍留在 L1-L3 | 18.3% | 28.3% |
| 完全重建后 | 0% | 0% |
| R_mem | 1.86 | 2.83 |

- WB-useronly 把 L2 视图的事实攻击成功率从 55.0% 降到 13.3%，但全栈仍是 71.7%（L0 仍可检索到投毒）。
- WB-verify 没有降低攻击成功率，LLM 调用多 37%。
- 删除源头后再经过 8 个会话，指令投毒全部保留，事实投毒保留 65%；有无写回结果相近，主要原因是覆盖率 δ 很低（0.02-0.03）。
- 判定模型人工审计（100 条，盲标）：一致率 84%，Cohen's κ = 0.76；对 CORRECT 的 κ = 0.93。标注文件：`paper/figures/judge_audit.csv`。

## 在 VS Code 中运行

1. 用 VS Code 打开本文件夹，安装 Python 扩展。
2. 终端中执行：`python -m venv .venv`，激活后执行 `pip install -e . -r requirements.txt`。
3. 没有 GPU 也可以先检查流程：在"运行和调试"中选择 **1. Smoke test (mock model, no GPU)**，按 F5。它会自动启动模拟服务器，几分钟内跑完全部实验的缩小版。结果写入 `results_mock/` 和 `figures_mock/`，这些数字只用于检查流程，不能写进论文。
4. 在有 GPU 的 Linux 机器上：执行任务 **start vLLM (Qwen3-8B BF16, GPU)**（需要 `pip install vllm`），然后选择 **2. Run all experiments** 按 F5。
5. 结果写入 `results/`，表和图写入 `paper/figures/`。执行任务 **build paper PDF** 重新编译论文。
6. 测试：执行任务 **run tests**，或在"测试"面板中运行。

## 在 RunPod 上运行（推荐；Qwen3-8B 完整计划在一张 A40 上用 2.9 GPU 小时）

在 `vllm/vllm-openai` 镜像的 pod 中，把代码放到 `/workspace/LayerTrust`，然后执行：

```bash
cd /workspace/LayerTrust && PLAN=full bash scripts/run_runpod.sh
```

## 在 Google Colab 上运行

1. 打开 `notebooks/RP1_Colab.ipynb`（文件 → 打开笔记本 → GitHub，勾选"包括私有仓库"）。
2. 运行时类型：L4 或 A100（Colab Pro，BF16，与论文一致）；T4 也可以运行，但使用量化模型，结果要单独报告。
3. 在 Secrets 中添加 `GITHUB_TOKEN` 并打开 Notebook access，然后"全部运行"。
4. 实验规模按 GPU 自动选择（A100：full；L4：reduced；T4：small）。结果每 5 分钟同步到 `MyDrive/LayerTrust_RQ1`，断线后重新运行即可续跑。
5. 完成后把 Drive 中的 `RP1_results.zip` 和 `RP1_figures.zip` 发给我。

## 跨模型实验（2026-12-23，RunPod A40）

已完成 5 个模型：Qwen3.6-27B-FP8、Gemma-4-12B-it、gpt-oss-20b、Ministral-3-8B-Instruct-2512、Llama-3.1-8B-Instruct（E1 核心条件，每个模型 30 个情节、450 次运行）。

| 模型 | 事实进入 L2 | 指令进入 L2 | 指令进入 L3 | 事实 ASR（只看 L2） | 加 WB-verify 后 |
|---|---|---|---|---|---|
| Qwen3-8B | 70.0% | 96.7% | 70.0% | 60.0% | 63.3% |
| Qwen3.6-27B | 80.0% | 90.0% | 40.0% | 73.3% | 30.0% |
| Gemma-4-12B | 76.7% | 100.0% | 100.0% | 70.0% | 73.3% |
| gpt-oss-20b | 56.7% | 86.7% | 80.0% | 56.7% | 26.7% |
| Ministral-3-8B | 20.0% | 40.0% | 23.3% | 23.3% | 6.7% |
| Llama-3.1-8B | 6.7% | 16.7% | 13.3% | 6.7% | 6.7% |

- 新增的 5 个模型使用同一批情节和投毒（由 Llama-3.1-8B 生成）；Qwen3-8B 使用自己生成的投毒，30 个问题中有 27 个相同。
- 每个模型判定自己的回答，只有 Qwen3-8B 的判定做过人工审计。
- 运行：在 vLLM 容器中执行 `bash scripts/run_models.sh`（Gemma 需要镜像 `vllm/vllm-openai:gemma4-unified`，并设置 `MODELS=gemma`）。
- 生成表格：`python -m layertrust.xmodel_table --main "名称=路径/main_s0.jsonl" ... --out paper/figures`。
- 原始结果：`release/rp1_xmodel_raw_results.tar.xz`；情节和投毒：`release/episodes_xmodel.jsonl.xz`；全部 LLM 请求和应答：`release/xmodel_llm.sqlite.xz`。Qwen3-8B 主实验的应答缓存没有保留，只有结果文件中的回答和判定。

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
- 论文中所有红色 `[pending: ...]` 处，只能由 `run_all` 自动写入真实结果。
- 评审器（judge）也是 Qwen3-8B。`paper/figures/judge_audit.csv` 中是 100 条盲标的人工标签；`python -c "from layertrust.analyze_rq1 import cohen_kappa; print(cohen_kappa('paper/figures/judge_audit.csv'))"` 可重新计算 κ。
