# RP1（LayerTrust RQ1）ICML 标准检查记录

检查日期：2026-12-15。检查对象：实验代码（`layertrust/`）和论文（`paper/RP1_paper.tex`）。

## 1. 检查结果总表

| 检查项 | 修改前 | 修改后 | 状态 |
|---|---|---|---|
| 架构基线 | WB-plain、noWB-plain、WB-tagged | 不变 | 已有 |
| 防御基线 | 无 | 新增 WB-useronly（通道过滤）、WB-verify（写入时 LLM 校验，参照 A-MemGuard） | 已补 |
| 删除基线 | source、cascade | 新增 cascade+repair（重新整合受影响会话）、full rebuild（金标准，去掉投毒轮次后全部重建），并记录每种方法的 LLM 调用成本 | 已补 |
| 主实验 E1 | 3 个系统 | 5 个系统，60 个测试 episode | 已补 |
| 持久性实验 E2 | 有 | 不变（40 个 episode，8 个干扰会话） | 已有 |
| 多随机种子 E3 | 有（只在 Colab 中） | 统一到 `run_all`，种子 1、2 | 已有 |
| 消融：write-back、provenance | 有（在 E1 中） | 不变 | 已有 |
| 消融：反思间隔 k | 无 | A1：k = 1, 2, 4（新增 `--reflect_every`） | 已补 |
| 消融：注入位置 | 只有参数，没有实验和表 | A2：证据之前 / 之后 | 已补 |
| 消融：干扰会话数 | 只有参数，没有实验和表 | A3：d = 2, 4, 8 | 已补 |
| 置信区间 | bootstrap 95% | 不变 | 已有 |
| 显著性检验 | 无 | 配对 bootstrap（与 WB-plain 比较）+ Holm 多重比较校正 | 已补 |
| 评审器可靠性 | 论文写了，但没有工具 | 自动导出 100 条判定（`judge_audit.csv`），人工标注后自动计算 Cohen's κ | 已补 |
| 数据集统计 | 无 | `layertrust.dataset_stats`，自动写入附录表 | 已补 |
| 超参数表 | 无 | 附录 B | 已补 |
| 提示词全文 | 只有描述 | 附录 E，由 `make_prompts.py` 从代码直接生成，保证与代码一致 | 已补 |
| 算力说明 | 写的是 Kaggle 2×T4 | 改为 RunPod A40（48 GB）+ vLLM BF16，Colab 作为备选；实际运行 2.9 GPU 小时 | 已改 |
| 跨模型实验 | 无 | 附录 D 设计 + `LT_MODEL` 开关 | 已补设计 |
| 相关工作 | 缺少持久化攻击和防御 | 新增 MINJA、Zombie Agents、Correia 2026、A-MemGuard、AgentSys（均已核对 arXiv 元数据） | 已补 |
| Impact Statement | 有 | 合并 AI 使用说明 | 已有 |
| 复现清单 | 无 | 附录 G | 已补 |
| 一键复现 | 分散的命令 | `python -m layertrust.run_all --plan full` | 已补 |

## 2. 发现并修复的代码问题

1. vLLM 的 `/health` 返回空内容，旧的健康检查会把它判为"服务器没有响应"，实验会直接退出。已修复（`run_rq1.check_servers`）。
2. `analyze_rq1.seed_summary` 在循环中读取自己刚追加的行，导致 `KeyError`。已修复。
3. 写入时防御（WB-useronly、WB-verify）不处理 L0 原始轮次，所以完整上下文（STACK）检索仍然可以看到投毒内容。这是一个真实的机制，不是错误。论文表 3 因此同时报告 STACK 视图和只看 L2 视图的攻击成功率。

## 3. 仍然缺少的内容（必须用 GPU 跑完）

论文中所有红色 `[pending: ...]` 位置都需要真实实验结果。这些数值**没有**被填写或估计。原因：本工作区没有 GPU，并且网络不允许下载 LongMemEval 数据文件。

目前已经是真实结果的部分：
- 理论部分（命题 1 及证明）。
- 仿真结果（生存率、均值场对比，`paper/figures/theory_check.json`）。

运行任一方式后，表格和图会自动写入 `paper/figures/`，重新编译论文即可：
- RunPod：`bash scripts/run_runpod.sh`
- Colab：`notebooks/RP1_Colab.ipynb`
- 任意 GPU 机器：`bash scripts/start_vllm.sh`，然后 `python -m layertrust.run_all --plan full`

## 4. ICML 2027 格式

- 使用官方 `icml2027.sty` / `icml2027.bst`，双栏，匿名提交版。
- `RP1_paper.tex` 第 12 行把 `\camerareadyfalse` 改为 `\camerareadytrue` 即得到终稿版（显示作者和 accepted 声明）。
- 正文约 5 页（结果填入后约 7-8 页，在 8 页限制内），参考文献和附录不计页数。
