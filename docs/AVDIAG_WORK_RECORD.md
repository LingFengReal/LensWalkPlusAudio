# LensWalk-AVDiag 工作记录（截至 2026-12-22）

目标：在 LensWalk（Planner–Observer 智能体视频理解框架）上做一个**面向音画冲突的诊断式取证框架**。最初在 MMA-Bench 上开发；从 2026-12-14 起改为**与数据集无关的通用规则**，并接入 AVHBench 作为第二个数据集。

- 本仓库（改造版）：`/export/space0/li-l/lenswalk`（远端 `plusaudio`，分支 main）
- 原版：`/export/space0/li-l/lenswalk_origin`
- 实验目录：
  - `MultiTest/MMA_Bench`：MMA 专用的 profile、运行记录和报告（V1–V8）；
  - `MultiTest/bench_common`：通用多数据集评测框架（adapter、运行器、计分、profile），自 G 阶段起所有运行都放在这里。
- 方案文档：
  - `MultiTest/MMA_Bench/MMA-Bench_改进方案_AVDiag.md`（M1–M4），各阶段报告在 `MultiTest/MMA_Bench/avdiag/`；
  - `docs/AVDIAG_GENERALIZATION_PLAN.md`（通用化计划 A–G，§9 记录实施状态）。

## 1. 系统与评测设置

- **Planner**：Qwen3.6-27B AWQ（vLLM，TP2，bf16 激活，关闭 thinking，temperature 0）。
- **Observer**：MiniCPM-o-4.5（bf16），6 个单卡副本；同时处理 12 题（"C12"布局，需要 8 张 ≥46 GB 的卡）。
- 每题最多 8 轮。工具：scan / segment / stitched observer（音频+画面）、`audio_observer`（盲听，只有音频）、finish。
- 每次运行由 supervisor 按 profile 完成：部署 → 健康检查 → 6 副本 preflight → 推理 → 计分 → 停止服务。
  - MMA 旧变体使用 `MMA_Bench/supervise_mma.py`；
  - 通用框架使用 `bench_common/supervise_bench.py`。
- 数据：
  - **MMA pilot150**（开发集）：25 组 × {baseline 原始视频, replace_diff 音频互换} × {音频题, 视觉题, 匹配题}。
  - **MMA test600**（留出测试集）：6 个单元格各 100 题。
  - **AVHBench dev**：310 题。
  - **AVHBench test**：4982 题。
  - AVHBench 的划分方式见 §6.3。
- **主指标**：MMA 用**修正标签**下的答对题数，同时报告官方标签；AVHBench 用论文的 P/R/F1/Yes 比例。
- **统计**：配对比较用 McNemar 精确检验；同配置重跑的波动约 ±2/150。

## 2. 仓库提交

| 提交 | 日期 | 内容 |
|---|---|---|
| 354c11f | 2026-11-18 | LensWalkPlusAudio：Observer 接收原始音频（音视频 QA） |
| 3450575 | 2026-11-27 | AVDiag M1（盲听 `audio_observer`）与 M2 诊断协议（提示 v1/v2/v2_free、中立提问检查、匹配题封闭核实与 finish 延迟） |
| 1e9686d | 2026-12-08 | AVDiag M4（来源标记）与 M3（自动预诊断） |
| 未提交 | 2026-12-13 | M3 插入方式修正（§5） |
| 未提交 | 2026-12-14 — 12-22 | 通用化 A–F 与 G 阶段第 1 轮措辞调整（§6） |

- **未提交的文件**：
  - 修改：`utils/avdiag.py`、`eval/infer_bench_summ_vcs.py`、`benchmarks/paper_benchmarks.py`、`tests/test_avdiag.py`、`tests/mock_avdiag_m3m4_smoke.py`；
  - 新增：`tool_configs/vcs_av_generic_v1.yaml`、`tests/test_avdiag_generic.py`、`tests/mock_avdiag_generic_smoke.py`、`docs/AVDIAG_*.md`。
- 所有 AVDiag 功能都由 profile 中的 `experiment.avdiag` 开启，默认关闭，原版和旧变体都可以原样复现。
- 以上提交都还没有推送。推送由用户自己执行：`git push plusaudio main`。
- `api_env.sh` 含真实密钥，不进入版本库。

## 3. 模块

| 模块 | 内容 | 开关 / 位置 |
|---|---|---|
| M1 盲听 | `audio_observer` 只送原始音频、不送画面；runtime 校验 `audio_only_qa`、图片数为 0 | `vcs/function/audio_observer.py`, `utils/qa_runtime.py` |
| M2 诊断协议（legacy） | Planner 诊断规则 / JSON、中立提问检查、匹配题封闭选项核实 + 一次 finish 延迟；依赖 MMA 题面正则（`question_kind` / `parse_options`） | `utils/avdiag.py`, `eval/infer_bench_summ_vcs.py` |
| M3 先诊断 | 首轮前自动做两次全片观察：(A) 盲听，(B) 只看画面、不给音频；按视频缓存，同组题目共用；Planner 先写 `Pre-diagnosis: consistent/conflict/unknown` | `pre_diagnosis` |
| M4 来源标记 | 音视频 Observer 的每条音频描述标为 `[heard]` 或 `[inferred-from-visual]` | `source_tags` |
| **generic_v1**（通用证据协议） | 规则不读题面，见下文 | `rules: "generic_v1"`，`VCS_REASON_PROMPT_AVDIAG_GENERIC_V1`，`tool_configs/vcs_av_generic_v1.yaml` |

generic_v1 的工作方式：
- **Planner 自行声明**：
  - 题目需要哪类证据，写在 `Evidence needed:` 行，取值为 heard / seen / relation / heard+seen / neither，只记录、不触发任何检查；
  - 答案依据的证据类型，写在 `finish.evidence_basis`（必填枚举）。
- **程序干预只看声明和已收集的证据**，每题最多一次，并且剩余轮数需 ≥2：
  - basis 属于 {heard, relation, heard+seen}，但还没做过盲听 → 推迟结束，原因记为 `no_blind_listening`；
  - basis 为 relation，但还没做过 ≥2 个候选的封闭核实 → 推迟结束，原因记为 `no_closed_set_check`。
- **两种方法**：G1 = generic_v1，不做预诊断；G1P = generic_v1 + 通用版预诊断。

## 4. 实验结果（MMA-Bench）

### 4.1 第 0 步：Observer 盲听探针（2026-11-19，gp36）

- 去掉画面后，说出画面类别的比例从 28% 降到 0%；但命中率只提高 6 个百分点，53% 的回答是"其他或模糊"。
- 结论：保留 M1，作为不受画面污染的独立证据。
- 探针用掉的 50 个额外 replace_diff 组已从测试集中排除。

### 4.2 pilot150 变体（修正标签，/150）

| 单元格（各 25） | 原版 | M0 | V1 | V3 | V4 | V5 | V6 | V2 | V7 | V8 | V8-fix | G1 r0 | G1 r1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline 音频 | 24 | 22 | 20 | 20 | 19 | 22 | 21 | 20 | 21 | 20 | 22 | 23 | 21 |
| baseline 匹配 | 15 | 25 | 22 | 13 | 15 | 19 | 21 | 21 | 23 | 18 | 19 | 23 | 22 |
| baseline 视觉 | 24 | 23 | 23 | 24 | 24 | 24 | 24 | 23 | 23 | 24 | 24 | 23 | 24 |
| replace_diff 音频 | 1 | 6 | 16 | 12 | 12 | 12 | 15 | 15 | 17 | 14 | 11 | 14 | 16 |
| replace_diff 匹配 | 9 | 14 | 11 | 21 | 20 | 25 | 23 | 16 | 23 | 25 | 24 | 23 | 23 |
| replace_diff 视觉 | 22 | 24 | 23 | 23 | 24 | 24 | 25 | 24 | 23 | 19 | 23 | 21 | 25 |
| **合计** | 95 | 114 | 115 | 113 | 114 | 126 | **129** | 119 | **130** | 120 | 123 | 127 | **131** |

变体定义：
- **M0**：改造版，Observer 接收音视频。
- **V1** = M0 + M1。
- **V3** = V1 + M2 提示；**V4** = V3 + 中立提问检查。
- **V5** = V4 + 降低盲听权重 + 匹配题封闭核实 + 把选项交给盲听。
- **V6** = V5 去掉选项注入（盲听自由描述，由 Planner 映射到选项）。
- **V2** = V1 + M4；**V7** = V6 + M4。
- **V8** = V6 + M4 + 第一版 M3；**V8-fix** = V6 + M4 + 修正后的 M3（§5）。
- **G1 r0 / r1**：generic_v1 第 0 轮 / 第 1 轮措辞（§6.5）；r1 在 gp40 上运行。

运行机器：M0–V6 在 gp40（RTX A6000）上，V2/V7/V8/V8-fix/G1 r0 在 gp41（A40）上。V7 ≈ V6，说明换机器的影响不大。

要点：
- **M1 解决了音频互换的音频题**：V1 vs M0 在该单元格上从 6 升到 16（p=0.006）。代价是匹配题：盲听在原始视频上听错，Planner 把它当作权威。
- **M2 的诊断 JSON 基本没被执行**（符合率约 3%），中立提问检查从未触发。V3/V4 的变化主要来自"何时调用盲听"。
- **V5**：封闭核实修好了匹配题的"no"偏向（replace_diff 匹配 25/25）；但把 49 个选项交给盲听会产生"吸附类别"错误。
- **V6** 是最佳的 MMA 专用变体：129/150，相对 M0 +24 −9，p=0.013。Planner 自发形成两段式盲听：先自由描述，再拿短候选单核实。

### 4.3 留出测试集 test600（2026-11-27，gp40，只跑一次）

| 变体 | 修正标签 | 官方标签 |
|---|---|---|
| M0 | 447（74.5%） | 397 |
| V1 | 452（75.3%） | 400 |
| **V6** | **489（81.5%）** | 434 |

- V6 vs M0：+82 −40，p=0.00018（Holm 校正后 0.00054）。V6 vs V1：p=0.0008。V1 vs M0：p=0.68。
- V6 是一种取舍：
  - 收益在音频互换视频上：匹配 +50，音频 +21；
  - 代价在原始视频上：匹配 −20，音频 −9。
- 匹配题平衡准确率：M0 70.0%，V6 85.0%。
- 原始视频占比超过约 71% 时，V6 与 M0 大致持平，下结论时必须说明这一点。
- **局限**：V1–V8 的规则依赖 MMA 的题面（题型正则、选项解析），在 MMA 上的提升只能说明"针对这个数据集调过之后有效"。这是 §6 通用化工作的出发点。

### 4.4 M4 与第一版 M3（2026-12-11，gp41）

报告：`MultiTest/MMA_Bench/avdiag/M3_M4_pilot150_REPORT.md`

| 比较 | 结果 | p |
|---|---|---|
| V2 vs V1（M4） | +12 −8 | 0.50 |
| V7 vs V6（M4） | +7 −6 | 1.0 |
| V8 vs V7（M3） | +8 −18 | 0.076 |

- **M4 没有可测出的效果**。只有 44–51% 的观察带标记，并且 `[heard]` 远多于 `[inferred-from-visual]`（V7：150 vs 27）。
- **第一版 M3 比 V7 少 10 题**。原因是实现问题：预诊断以一条**内容为空的合成 assistant 工具调用消息**插入，Planner 模仿了这个格式。V8 中 61% 的 Planner 回合（359/587）没有任何文字（V6/V7 只有 2%）。

## 5. M3 修正与 V8-fix（2026-12-13 修正，2026-12-14 运行）

修正内容：
- `utils/avdiag.py`：用 `prediag_text` / `append_prediag` 取代 `prediag_messages`。两份观察作为一个证据块**追加到第一条 user 消息末尾**，不再伪造成 assistant/tool 回合。
- 证据块要求 Planner 先写出含 `Pre-diagnosis: ...` 的 THINK，并且不得回复空内容。
- 测试：`tests/test_avdiag.py`、`tests/mock_avdiag_m3m4_smoke.py` 已更新并通过。

V8-fix 结果（gp41，`MMA_Bench/runs/20261214_054355_gp41_modified_pilot_s0_e150`）：
- 修正标签 123，官方标签 109。
- 配对比较：
  - V7 → V8-fix：+11 −18，p=0.265；
  - V6 → V8-fix：+9 −15，p=0.31；
  - 旧 V8 → V8-fix：+11 −8，p=0.648。
- **空回复没有消失**：
  - 首轮空回复 116/150，全部轮次 384/481；
  - 预诊断判断行只写了 16/150（consistent 12、conflict 3、unknown 1）；
  - 27 题在第一轮就直接 finish。
- **原因不是合成消息**：空回复都是 Planner 不写文字、直接发工具调用；`reasoning` 字段也为空，因为服务端关闭了 thinking。
- **结论**：M3 在 MMA 上没有带来收益，不进入主线。

## 6. 通用化（计划 A–G，2026-12-14 起）

计划文档：`docs/AVDIAG_GENERALIZATION_PLAN.md`。原则是：对任何视频理解问题，Planner 都自行判断如何观察；程序不再根据数据集或题面切换策略。

### 6.1 A–D：lenswalk 内部（2026-12-14）

- **A**：generic_v1 规则、Planner 声明、通用的 finish 延迟（§3）。
  - legacy 规则（v1/v2/v2_free、预诊断、来源标记、工具描述）全部保持字节不变，由冻结哈希测试保证。
- **B**：统一 AV-QA 格式（manifest `kind = lenswalk_av_qa_v1`）。
  - Agent 可见的字段只有 id / question / video_path / duration / question_type；
  - answer / group_id / split / meta 只用于计分，推理循环会把其余字段剥掉（`AV_QA_SESSION_FIELDS`）。
- **C**：`inline_score=False` 时推理中不计分，统一交给 adapter 计分。
- **D**：防止重新引入特调的测试，全部通过：
  - `tests/test_avdiag_generic.py`：冻结 legacy 哈希；检查通用文本里没有任何数据集措辞（整词匹配）；断言 generic 路径下 `question_kind` / `parse_options` 的调用次数为 0；
  - `tests/mock_avdiag_generic_smoke.py`：4 道混合题，用哨兵值确认 meta/answer 不会进入任何模型请求。

### 6.2 bench_common：多数据集评测框架

位置：`MultiTest/bench_common/`，说明见其中的 `README.md`。

| 文件 | 作用 |
|---|---|
| `avformat.py`、`adapters/{base,mma,avhbench}.py` | 统一格式与数据集适配器；新数据集只需新增一个 adapter |
| `prepare.py` | 生成 prepared 文件（`prepared/<benchmark>/`） |
| `run_bench.py` | 通用运行器；要求 `inline_score=false`，generic profile 不允许打开 legacy 开关 |
| `supervise_bench.py`、`preflight.py` | 部署、preflight、推理、停止服务 |
| `score_run.py`、`compare_runs.py`、`stats.py` | 计分、配对比较（McNemar） |
| `make_profiles.py` | 生成 profile：`<benchmark>__<dataset>__<method>__<host>.json` |
| `storage.py` | 拒绝写入 `/export/ssd*`、`/host/ssd*`（实验室规定） |
| `tests/test_bench_common.py` | 13 项测试 |

- **MMA adapter 的等价性**：用它重新计分 V6/V7/V8，与旧的 `mma_score.json` 完全一致，包括逐题预测、单元格和 follows 统计。
- **方法**：M0 / V1 / V6 / G1 / G1P；**数据集**：mma-pilot150 / avh-dev / avh-test。gp41 上有 15 个 profile，gp40 上有 G1/G1P × {mma-pilot150, avh-dev} 共 4 个，全部通过 `run_bench --check`。

### 6.3 E：AVHBench adapter

- **同源视频分组**：按画面签名（第 10/60/120 帧，16×9 灰度）或音频包络相关系数 ≥0.95 求连通分量，得到 1057 组，其中 820 组是互换对，另有 170 条音频关联。938 个互换视频中有 937 个找到了画面相同的原视频。
- **dev / test 划分**：dev = 40 个互换对组 + 20 个其他组（seed 42），共 310 题；test 为其余 4982 题。两者按组划分，没有重叠。
- **剔除的数据问题题**：共 10 道，包括 5 道完全重复、4 道标签相互矛盾的重复，以及 1 道不符合模板的题。
- **证据标签（只用于计分）**：vdah→heard，advh→seen，matching→relation，caption→heard+seen。
- **已知偏差**：互换视频上的 VdAH/AdVH 题几乎全是 "no"（dev 中 46/48），所以必须结合原始视频上的成绩和 Yes 比例一起看。
- **V6 在 AVHBench 上会误判题型**：例如 Matching 题会被当成视觉题，不触发封闭核实。这正是"特调"的表现，可作对照。

### 6.4 F：profile 生成器

见 §6.2 的 `make_profiles.py`。M0/V1/V6 的方法设置与原 MMA profile 完全一致，由程序断言。

### 6.5 G：dev 运行与措辞调整（进行中）

**冒烟测试（2026-12-14，gp41）**
- G1 在 avh-dev 前 10 题上答对 8/10，无效回答 0。
- 第一次冒烟测试在 preflight 阶段失败：一个 25fps、10 秒的视频在 stitch128 采样后去重只剩 125 帧。已把断言放宽为"送入的帧数 = 采样帧数，且在 128 的 90%–100% 之间"，这次运行记入 `bench_common/runs/INVALID_RUNS.md`。

**第 0 轮：G1 在 MMA pilot150 上（2026-12-14，gp41，`bench_common/runs/mma-bench/20261214_055809_gp41_G1_mma-pilot150_s0_e150`）**
- 修正标签 127，官方标签 113；平均 4.39 轮；推理耗时 13.4 分钟。
- 配对比较：V6 → G1 +8 −10，p=0.81；V7 → G1 +8 −11，p=0.65；V8-fix → G1 +14 −10，p=0.54。
- **结论**：不针对 MMA 写规则的通用版本，和专门调过的 V6/V7 没有显著差别。
- 弱项：replace_diff 音频题 14（V7 为 17），replace_diff 视觉题 21（V6 为 25）。
- 声明情况：
  - `finish.evidence_basis` 填写率 150/150，与标签一致 0.67，主要是把 heard/relation 判成 heard+seen；
  - finish 延迟 7 次（`no_closed_set_check` 4 次，`no_blind_listening` 3 次）。
- **问题**：首轮空回复 126/150，全部轮次 528/658，`Evidence needed:` 只声明了 7/150。

各变体的空回复情况对比：

| 变体 | 首轮空回复 | 全部轮次空回复 |
|---|---|---|
| V6 | 0/150 | 13/579 |
| V7 | 0/150 | 13/577 |
| 旧 V8 | 150/150 | 359/587 |
| V8-fix | 116/150 | 384/481 |
| G1 r0 | 126/150 | 528/658 |
| G1 r1 | 0/150 | 58/584 |

- **判断**：凡是要求"在 THINK 里写一行 `X: a|b|c`"的规则（M3、G1 第 0 条），Planner 都会跳过 THINK，直接调用工具。
- **空回复是否影响准确率无法判断**：首轮有文字的题对了 23/24，空的对了 104/126；但有文字的题全是视觉题和匹配题，replace_diff 音频题的 25 题全部是空回复，题型与空回复混在一起。

**第 1 轮措辞调整（2026-12-22，gp40）**
- 第 0 条：每次调用工具前必须先写文字；首轮回复以 `Evidence needed:` 行开头，并附一句理由。
- 预诊断说明：从"first THINK step"改为"first reply"。
- 第 6 条：finish 前先写一段简短的证据总结。
- 新增一项对应测试；第 0 轮的原文保存在第 0 轮 run 的源码快照中。
- 运行脚本：`bench_common/scripts/run_G_tune1_gp40.sh`，日志 `bench_common/runs/G_tune1_gp40_chain.log`。
  - 顺序：G1 MMA pilot150 → 门槛检查（首轮空回复率 ≤50% 才继续）→ G1 avh-dev → G1P avh-dev。
- 第 0 轮在 A40 上、第 1 轮在 RTX A6000 上，比较时要注意硬件不同。

**第 1 轮：G1 在 MMA pilot150 上（`bench_common/runs/mma-bench/20261222_023901_gp40_G1_mma-pilot150_s0_e150`）**
- 修正标签 **131**，官方标签 116；平均 3.89 轮；推理耗时 11.3 分钟。
- 单元格：baseline 音频 21、匹配 22、视觉 24；replace_diff 音频 16、匹配 23、视觉 25。
- 配对比较：V6 → G1r1 +11 −9，p=0.82；V7 → G1r1 +10 −9，p=1.0；V8-fix → G1r1 +14 −6，p=0.115；G1r0 → G1r1 +14 −10，p=0.54。
- **空回复问题已解决**：首轮空回复 0/150，全部轮次 58/584（V6/V7 约 2%）。
- 声明情况：
  - `Evidence needed:` 声明 150/150，与标签一致 **1.00**；
  - `evidence_basis` 填写 149/150，一致 0.96。
- 第一个工具：问声音的 50 题都先调用盲听，其余题先用 scan/segment。这是 Planner 自己按声明选的，程序没有按题型干预。
- finish 延迟 19 次（`no_closed_set_check` 18 次，`no_blind_listening` 1 次）。
- 门槛检查通过。但在 MMA 运行期间，另一位用户开始占用 GPU 3 和 7，脚本按设计在 AVHBench 运行前中止。之后改为等所有卡连续空闲 10 分钟再用 `AVH_ONLY=1` 继续，最多等 24 小时。

**第 1 轮：AVHBench dev（310 题，gp40，2026-12-22）**
- 运行目录：`bench_common/runs/avhbench/20261222_034219_gp40_G1_avh-dev_s0_e310`、`20261222_040738_gp40_G1P_avh-dev_s0_e310`。

| 指标 | G1 | G1P |
|---|---|---|
| 正确 / 310 | 258（83.2%） | **264（85.2%）** |
| 平衡准确率 | 0.834 | 0.854 |
| 原始视频（198 题）平衡准确率 / Yes 比例 | 0.784 / 0.59 | 0.821 / 0.58 |
| 互换视频（91 题）平衡准确率 / Yes 比例 | 0.966 / 0.09 | 0.989 / 0.04 |
| Matching 题 原始 / 互换 | 38/56 / 39/43 | 37/56 / **43/43** |
| VdAH 题 原始 / 互换 | 80/98 / 27/28 | 83/98 / 28/28 |
| AdVH 题 原始 / 互换 | 37/44 / 19/20 | 39/44 / 18/20 |
| 无效回答 | 3 | 0 |
| 首轮空回复 / 全部轮次空回复 | 0 / 27/1257 | 0 / 76/743 |
| `Evidence needed` 一致率 | 0.945 | 0.981 |
| `evidence_basis` 一致率 | 0.889 | 0.968 |
| finish 延迟 | 36 | 14 |
| 平均轮数 / 中位耗时 | 4.06 / 46 s | 2.40 / 24 s |

- G1 → G1P：+26 −20，p=0.46，**差异不显著**。G1P 轮数和耗时约减半。
- **两个方法的共同短板**：原始视频上的 Matching 题，只答对约 2/3（正确答案都是 yes，模型常误判为不匹配）。这与 MMA test600 上 V6 在原始视频匹配题上的损失是同一类问题。
- **G1P 的预诊断误报很多**：原始视频上判为 conflict 的有 94/198，而互换视频上 83/91 正确判为 conflict。准确率没有因此下降，说明 Planner 之后还会继续核实；但这个判断本身不可靠。
- **通用规则无需修改就能用在 AVHBench 上**：三类题型的 `Evidence needed` 都由 Planner 自行正确判断，程序没有识别数据集。
- 尚未在 AVHBench dev 上跑 M0 / V1 / V6 对照，所以还不能说明通用规则相对基线的提升。

**第 2 轮：预诊断误报的分析与修改（2026-12-23，gp40）**

问题：G1P 在 AVHBench dev 的原始视频上，把 94/198 题判为冲突（互换视频 83/91）。分析出三个原因：
1. **盲听退化成单标签**：预诊断的盲听提问在 110/111 段视频上只输出 `Labels with acoustic features: X -> Y` 这样的单标签，而且经常听错（例如引擎被听成直升机、演讲被听成电锯）。冲突的定义因此很容易被一个错误标签满足。
2. **判断受问题影响**：同一段视频的不同题目看到的是完全相同的 (A) 和 (B)，但 56 段原始视频中有 21 段得到了不同的判断。
3. **冲突直接决定答案**：原始视频上，判为冲突的 Matching 题只对 13/32，判为一致的对 21/21。

离线评估：
- 方法：回放判断（`bench_common/prediag_replay.py`，只用 Planner），并单独重跑盲听（`bench_common/blind_requery.py`，只用 Observer），每段视频判断一次。结果在 `bench_common/runs/prediag_replay/`。
- **数据标签问题**：AVHBench dev 中有 11 段标为"原始"的视频，与画面相同的孪生视频音频不同，或与画面不同的视频共用音频。每组里至少有一段实际是互换视频，所以误报率另按排除这 11 段后的 45 段（"干净"）统计。
- 盲听提问的单标签率：
  - 原预诊断提问（q0）：AVH 110/111，MMA 50/50；
  - Planner 平常用的短提问（q2）：100%；
  - 新提问 q1：0%，平均约 700 字符。

| 盲听 (A) | 判断标准 | AVH 原始误报（干净 45） | AVH 互换检出（43） | MMA 原始误报（25） | MMA 互换检出（25） |
|---|---|---|---|---|---|
| 循环内判断（看到问题，按题统计） | — | 原始 94/198 题 | 83/91 题 | — | — |
| 原 (A) | v0（不看问题，标准不变） | 27/45 | 41/43 | 13/25 | 24/25 |
| 原 (A) | v1（收紧） | 12/45 | 40/43 | 11/25 | 21/25 |
| 原 (A) | v2（逐步判定） | 10/45 | 34/43 | 12/25 | 23/25 |
| q1 | v0 | 21/45 | 41/43 | 10/25 | 24/25 |
| q1 | v1 | 13/45 | 39/43 | 8/25 | 23/25 |
| **q1** | **v2** | **10/45** | 36/43 | **6/25** | 23/25 |

- 只去掉问题（v0）时，AVH 上的误报反而增加；收紧标准后误报明显下降。q1 在 MMA 上改善明显。
- q1 + v2 在两个数据集上综合最好：Youden 指数在 AVH 上为 0.62，在 MMA 上为 0.68。
- **选定方案**：
  - P1：预诊断盲听改用 q1；
  - P2：由 Planner 模型单独做一次不看问题的判断（v2 标准），每段视频一次，结果和理由写进证据块；
  - P4：判断只作为假设。判为冲突且答案依据声音时，必须先做封闭集核实；程序上新增推迟结束的原因 `prediag_conflict_unverified`。
  - legacy 路径（V1–V8）不变，冻结哈希测试通过。
- 新增测试并通过：`tests/test_avdiag_generic.py` 共 26 项（包括判断请求中不含问题），`tests/mock_avdiag_generic_smoke.py` 预期在有预诊断时出现 `prediag_conflict_unverified`。

**第 2 轮完整运行（2026-12-23，gp40）**
- 运行目录：`bench_common/runs/avhbench/20261223_042531_gp40_G1P_avh-dev_s0_e310`、`bench_common/runs/mma-bench/20261223_044245_gp40_G1P_mma-pilot150_s0_e150`。

| 方法 | AVH dev /310 | AVH 干净 285 题 | AVH 原始 Matching（干净 45） | MMA pilot150 /150 |
|---|---|---|---|---|
| G1（第 1 轮，无预诊断） | 258 | 245 | 36 | **131** |
| G1P 第 1 轮 | **264** | **251** | 35 | — |
| G1P 第 2 轮（P1+P2+P3+P4） | 262 | 249 | **38** | 125 |

- **配对比较**：
  - AVH：G1 → G1P r2 +21 −17，p=0.63；G1P r1 → r2 +19 −21，p=0.88。
  - MMA：G1 → G1P r2 +9 −15，p=0.31；V7 → G1P r2 +8 −13，p=0.38。
- **误报下降了，但不足以带来收益**：
  - 按题统计：原始视频的冲突率在 AVH 上从 94/198 降到 60/198，MMA 上为 21/75；
  - 互换视频的冲突检出在 AVH 上从 83/91 降到 71/91，其中 14 题被误判为一致。
- **P4 的程序检查一次也没有触发**：判为冲突、且答案依据声音的题，Planner 都主动做了封闭集核实。但核实后仍跟着冲突的判断作答：AVH 原始视频上判为冲突的 Matching 题只对 4/19，MMA 原始视频上判为冲突的题只对 11/21。
- **数据标签问题**：AVH 的 11 段可疑视频（25 题）上，三个方法都是 13/25。
- **结论**：在两轮 dev 调整之后，预诊断在两个数据集上都没有显著收益，在 MMA 上还低 6 题；它的好处是轮数和耗时约减半（AVH 平均 2.45 轮 vs 4.06 轮）。计划允许的两轮 dev 调整已经用完。
- **建议**：冻结 **G1** 作为主方法，G1P 作为效率变体或消融实验报告。

## 7. 计算环境记录

| 主机 | GPU | 状态 |
|---|---|---|
| gp40 | 8×RTX A6000 48GB | M0–V6、test600 在此运行；12-22 恢复可用，G 阶段第 1 轮在此运行 |
| gp41 | 8×A40 46GB | V2/V7/V8/V8-fix/G 第 0 轮在此运行；约 12-12 重启后 `/var/tmp` 中的运行环境丢失，12-14 已按冻结清单重建（`MMA_Bench/env_rebuild_gp41_r2/`，与第一次重建一致） |
| gp38 | 8 卡 | 12 月初被其他用户占用 |
| gp36 | 4090 | 两块卡掉线（Xid 79 / 154），需要管理员重启 |
| gp34 | 4×TITAN RTX 24GB | 不适合（不支持 bf16、显存不足、本机无运行环境） |

- **运行环境的位置**：
  - `/export/space0/li-l/.venvs/{qwen36-vllm,minicpm45}` 是指向各机本地 `/var/tmp` 的符号链接，换机器要用 `env_rebuild_gp4x/rebuild.sh` 重建；
  - 模型权重在 NFS `/export/space0/li-l/Models`。
- **gp 节点的 `/var/tmp`** 位于内存支持的 aufs 读写层：它不是 SSD，但重启后会清空。vLLM / Triton / HF 的缓存与 TMPDIR 都放在这里。
- **实验室存储规定（2026-12）**：程序不得写入本机 SSD（`/export/ssd*`），所有输出都写到 space0。
  - 已检查：现有程序和运行记录都没有写入 SSD；
  - `bench_common/storage.py` 会拒绝把输出写到 SSD 路径。

## 8. 注意事项

- 不要运行 `tests/mock_inference_smoke.py`：它会删除 `results/`。
- `runs/`、`experiments/` 下的已冻结运行记录不要修改。作废的运行记在两处：`MMA_Bench/avdiag/INVALID_RUNS.md` 和 `bench_common/runs/INVALID_RUNS.md`。
- 不上传数据集、测试日志和 `api_env.sh`。
- 不与其他用户共用 GPU：每次运行前确认没有任何进程占用显卡。
- pilot150 和 avh-dev 都是开发集。方法冻结之前，不跑 AVHBench test（4982 题，每个方法约 5–6 小时）；要跑之前先征得用户同意。

## 9. 下一步

1. **2026-12-23 用户确认：G1 冻结为主方法**，G1P 作为效率变体。方法说明和逐轮例子见 `docs/AVDIAG_G1_METHOD.md`；冻结校验为 `tests/test_avdiag_generic.py::test_g1_frozen`（系统提示、工具定义、盲听模块的哈希，以及 finish 检查的判定表）。已生成 `bench_common/configs/avhbench__avh-test__G1__gp40.json`，尚未运行。
2. 在 AVHBench dev 上补跑 M0 / V1 / V6 作为对照（约 1.5 小时）。
3. **2026-12-23 已完成：test 集标签预检（在跑任何 test 之前）。** 脚本 `bench_common/label_audit.py`（规则 v1，只用标签和画面/音频指纹，不看模型输出），在 dev 上复现了同样的 11 段 / 25 题。test：882 段原始片段中 118 段可疑（画面相同音频不同 112 段，与其他原始片段共用音频 10 段），共 318/4982 题。结果固定在 `bench_common/runs/label_audit/avh_test.json`（含 prepared 文件的 sha256，脚本拒绝覆盖）。test 报告同时给出全量和去掉这 318 题的干净子集。
4. 冻结方法后，征得用户同意，再跑 AVHBench test；也可以在 MMA test600 上复核。
5. 原始视频上的匹配题和音频题损失（V6 在 test600 上分别 −20、−9）仍是主要短板。
6. M4 暂不进入主线；M3 是否保留，以 G1P 的结果为准。
7. 2026-12-23 已提交 M3 修正、通用化改动和 G1 冻结（由用户推送）。同日修改 `Compare_Test/run_compare.py` 的 `snapshot()`，不再把 `api_env.sh`、`*.env.sh`、`.env` 打进运行快照；此前已有 43 个快照中的 31 个含 `api_env.sh`（冻结记录未改动），不要上传或分享运行目录。
