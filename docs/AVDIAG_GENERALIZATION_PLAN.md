# AVDiag 通用化改动计划：去除数据集特调，预留多数据集适配入口（2026-12-13）

## 0. 目标与原则

**目标**：对任何视频理解问题，由 Planner 根据问题本身判断需要什么证据、如何观察。

例如，MMA-Bench 的"音频互换"和 AVHBench 的"音轨互换"是同一类音画冲突。系统应当因为**问题在问"听到了什么"或"声音和画面是否一致"**而采用盲听、分开观察、封闭核实这套策略，而不是因为程序认出了某个数据集的题面才切换策略。

原则：

1. **Agent 内部不出现数据集。**
   - `lenswalk` 推理路径（Planner 提示、工具描述、守卫、预诊断）中，不得有任何依赖某个 benchmark 题面、选项格式或类别表的代码和文字；
   - 数据集名称、题型标签、条件标签（原始/互换）都不能传给 Planner 或 Observer。
2. **策略按"证据类型"表述，不按"题型"表述。**
   - 规则讨论的是"关于可听内容的结论需要什么证据"、"关于可见内容的结论需要什么证据"、"关于两者关系的结论需要什么证据"；
   - 规则不讨论"MMA 的匹配题怎么答"。
3. **程序干预只依据 Planner 自己的声明和会话中实际收集的证据，不依据对题面的正则识别。**
   - 程序可以检查"你声称答案取决于声音，但还没有做过盲听"；
   - 程序不能因为"题面里有 align"就强制走某个流程。
4. **数据集差异只放在适配层（adapter）**：原始数据 → 统一格式、答案格式说明（写进题面，像人类出题一样）、答案抽取与计分、分析用的单元格划分。
5. **旧变体可复现。** M0、V1–V8 的规则和开关保留为 legacy，字节不变，用回归测试锁定；新的通用版本是新的规则名，默认关闭。
6. **用跨数据集、零调参的测试来证明通用性**（见 §6）。

## 1. 现有的数据集特调清单

| # | 位置 | 内容 | 属于哪种特调 | 处理 |
|---|---|---|---|---|
| 1 | `utils/avdiag.py: question_kind()` | 按 MMA 题面的正则（"audio content" / "visual content" / "align"）判断题型；在 AVHBench 上会认错题型 | 识别题面 | **主线不再使用**，只留给 legacy 规则；题型改由 Planner 自己声明（§3.2） |
| 2 | `parse_options()` / `named_classes()` | 依赖 MMA 的 "Options: …. Answer …" 格式 | 识别选项格式 | 主线不再使用 |
| 3 | `guard_message`（M2 中立提问检查） | 只对 MMA 音频题、只拦截 MMA 选项名；V4–V8 中**从未触发** | 识别题面和选项 | 主线去掉程序拦截；"中立提问"保留为提示规则 |
| 4 | `prepare_blind_call` + `blind_options`（V5） | 把 MMA 的 49 个选项注入盲听 | 依赖类别表 | 主线去掉（V6 已关闭） |
| 5 | `finish_guard_message`（match_verify） | 仅在 `question_kind=="match"` 时推迟 finish | 识别题面 | 改为依据 Planner 在 finish 中的声明来触发（§3.3） |
| 6 | `AVDIAG_DIAGNOSTIC_RULES_V2(_FREE)` | 规则按 "Audio Content Questions / Alignment Questions / Visual Questions" 分节，含"映射到选项"、"答 yes/no" | 按 MMA 题型写的提示 | 重写为按证据类型的通用规则（§3.1） |
| 7 | `PREDIAG_KIND_HINTS`（12-13 的 M3 修正） | 按 `question_kind` 给出"这是音频题/视觉题/对齐题"提示 | 识别题面 | 删除；改为让 Planner 在预诊断时先自己判断问题依赖哪种证据 |
| 8 | `normalize_candidates` 注释、工具描述 | "MMA-Bench audio questions have 49 options" 等 | 文字 | 清理 |
| 9 | `tool_configs/vcs_mma_*.yaml` | 采样密度按 10 s 短片调（2 fps、时间标签粒度 1 s） | 按视频长度调参 | 第二阶段改为按时长自适应的统一配置（§3.5） |
| 10 | `VCS_REASON_USER_PROMPT` | "For multiple-choice questions, provide only the option letter"，与 MMA 的"答类别名"冲突 | 答案格式 | 不改共享提示（要与原版保持一致）；答案格式说明由 adapter 写进题面 |
| 11 | `MultiTest/MMA_Bench/run_mma.py`、`supervise_mma.py`、`mma_preflight.py` | 写死 `benchmark=="mma-bench"` 和 MMA 计分器 | 运行入口 | 抽出通用运行器加 adapter 注册表（§4） |
| 12 | 推理循环内计分 | `compute_score` 只抽选项字母；`question_type=="open-ended"` 会调用外部 judge | 计分 | 推理循环内不计分（或只作日志），统一由 adapter 事后计分 |
| 13 | `MultiTest/AVHBench/AVHBench_接入计划.md` §3.2–3.3 | 计划把 `av_kind` 传给 agent，并新增 `rules: v2_avh` | 计划中的特调 | **作废**，按本计划执行 |

不属于特调、保留不动的部分：
- `audio_observer`（盲听）及其 runtime 校验；
- 音视频 Observer；
- M3 的只看画面请求（`audio_qa=False`）和按视频缓存的观察；
- 封闭核实（`candidates`）这种机制本身。

这些都只依赖"视频有画面和音轨"，与题面无关。

## 2. 改动后的整体结构

```
原始数据集 ──adapter.prepare──> 统一格式 JSONL + manifest
                                   │  agent 只看到：question（含答案格式说明）、video_path、duration
                                   ▼
                     lenswalk 推理（通用 AV 协议，规则与数据集无关）
                                   │  all_conversations.jsonl（含 Planner 的声明、证据日志）
                                   ▼
             adapter.extract_answer / score / cells ──> 指标、单元格、配对检验
```

## 3. lenswalk 内部改动（推理路径）

### 3.1 通用证据协议（新规则名 `rules: "generic_v1"`）

替代 `AVDIAG_DIAGNOSTIC_RULES_V2_FREE`。规则正文为英文，以下是要点：

0. **先分析问题**。第一个 THINK 里写一行 `Evidence needed: heard | seen | relation | heard+seen | neither`，说明答案取决于：
   - 听到的内容；
   - 看到的内容；
   - 两者的关系（是否一致、声音是否来自可见物体、是否同步）；
   - 两者都需要（例如同时描述画面和声音）；
   - 都不涉及（普通视频问题）。
   
   这个判断由 Planner 自己做，程序只记录，不纠正。
1. **独立性**：音轨可能与画面不符（配音、替换、画外音）。带画面的 Observer 可能把画面暗示的声音说成"听到了"。在分别核实之前，音频证据和视觉证据视为相互独立。
2. **关于"可听内容"的结论**（heard，以及 relation 中涉及声音的部分），例如"有什么声音"、"X 是否在发声"、"有没有人说话"：
   - 必须有盲听证据（`audio_observer`）支持：先用中立问题自由描述；再对竞争假设做一次封闭核实，候选包括画面暗示的声音，以及任何 Observer 报告过的其它声音；
   - 只靠视觉证据不能判定"有某个声音"，也不能判定"没有某个声音"。
3. **关于"可见内容"的结论**：以视觉证据为准；听到某个声音不能推出某物可见。
4. **关于两者关系的结论**：
   - 分别得到声音的描述和画面的描述，由 Planner 自己比较；不要让 Observer 直接判断"是否一致"；
   - 只有当封闭核实判定"可见声源应有的声音"不一致，并且另一个候选（或"都不是"）更符合时，才判定不一致；
   - 措辞不同本身不是冲突证据。
5. **evidence = neither 的问题**：按普通 LensWalk 流程观察，不为音频多花调用。
6. **中立提问**：在拿到盲听证据之前，不要把自己对声音的猜测写进查询。
7. **答案格式**：按题目要求作答（选项字母、类别名、yes/no、一句话等，由题面说明）。

这样，MMA 的三种题、AVHBench 的 VdAH / AdVH / Matching / Captioning，以及普通视频问答，走的是同一套规则。区别只在于 Planner 对第 0 条的判断。

注意：规则里不能出现任何 benchmark 的题面原句、选项格式或类别名，由 §5 的 lint 测试保证。

### 3.2 Planner 的声明（程序干预的唯一依据）

M2 的诊断 JSON 符合率只有约 3%，说明自由文本里的复杂结构不可靠，所以改为两处轻量声明：

- **首轮 `Evidence needed:` 行**（3.1 第 0 条）：用正则解析，只用于记录和分析，**不用于触发任何干预**。
- **finish 工具新增必填参数 `evidence_basis`**：枚举 `heard | seen | relation | heard+seen | neither`，表示最终答案依据哪类证据。
  - `tool_call_strict_schema` 已开启，Planner 必须填写，不依赖它的服从率；
  - 写在新的工具配置里（§3.5），旧配置不变。

离线分析时，用 adapter 提供的人工题型标签检查 Planner 声明的准确率。这个标签只出现在计分侧。这本身就是"Planner 能否自行判断观察方式"的直接指标。

### 3.3 通用的程序干预

| 干预 | 触发条件（只看声明和证据日志） | 说明 |
|---|---|---|
| finish 推迟（取代 match_verify） | `evidence_basis ∈ {heard, relation, heard+seen}` 且本会话还没有盲听 → 推迟一次，要求先盲听；`evidence_basis == relation` 且没有做过 ≥2 个候选的封闭核实 → 推迟一次，要求核实 | 每个会话最多推迟一次，剩余轮数不足时不推迟（沿用现有逻辑）；推迟次数和原因都记日志 |
| M3 预诊断 | 对**每个有音轨的视频**都执行（不看题面）；判断请求中不再给出题型提示，改为请 Planner 先写 `Evidence needed:`，再写 `Pre-diagnosis:` | 是否进入主线，取决于修正版 V8 的结果（§6 第 1 步）。长视频要限定覆盖范围：盲听每次最多 16 s，按时长均匀取窗，并且计入预算 |
| query guard | 删除 | 从未触发；"中立提问"保留为第 6 条规则 |
| 选项注入、M4 来源标记 | 主线不用 | 没有效果或效果为负，见各报告 |

旧的 `question_kind` 路径保留在 `rules: "v2" / "v2_free"` 下，让 V5–V8 可以原样复现。`generic_v1` 的代码路径不得调用 `question_kind` / `parse_options`，用单元测试断言。

### 3.4 推理循环

- 不再把 `item["question"]` 传给守卫函数，改为传会话证据状态（`blind_done`、`verified` 等）和 finish 参数。
- 推理循环内的计分改为可关闭（`--inline_score false`），通用运行器默认关闭。`open-ended` 不再在循环里调用外部 judge，计分统一交给 adapter。
- 记录中新增：
  - `avdiag.evidence_needed`（首轮声明）；
  - `avdiag.evidence_basis`（finish 声明）；
  - `avdiag.deferrals[]`（每次推迟的原因）。

### 3.5 工具配置

- 新增 `tool_configs/vcs_av_generic_v1.yaml`：
  - `audio_observer` 的描述去掉 MMA 用语；
  - finish 增加 `evidence_basis` 参数；
  - 第一阶段采样参数沿用 `vcs_mma_avdiag_v3.yaml`（10 s 短片的设置），保证在 MMA 上和 V6 可比。
- 第二阶段：采样默认值改为按时长自适应（短片高 fps，长视频受帧数上限约束），一份配置覆盖短片和长视频。之后在长视频数据集上验证。

## 4. 多数据集适配入口（预留格式）

### 4.1 统一数据格式（manifest `kind = lenswalk_av_qa_v1`）

每条记录分两部分：

| 字段 | agent 可见 | 说明 |
|---|---|---|
| `id` | 否（只作键） | `{benchmark}:{原始 id}` |
| `video_path`、`duration` | 是 | ffprobe 实测；视频必须有音轨，或标明 `has_audio=false` |
| `question` | 是 | 原题面，加上 adapter 补的答案格式说明（例如 "Answer with a single class name." / "Answer 'yes' or 'no'."） |
| `answer` | 否 | 计分用 |
| `answer_format` | 否 | `choice_letter / class_name / yes_no / free_text`，决定答案抽取方式 |
| `group_id` | 否 | 同一视频（或同一源视频派生的视频）的题共享 `group_id`；数据划分按组进行，防止 M3 缓存跨集合泄漏 |
| `split` | 否 | `dev / test / …` |
| `meta` | **否** | 数据集特有的分析字段：人工题型（heard/seen/relation/…）、条件（original/swapped）、任务名等 |

推理入口加一个**隔离检查**：只读取"agent 可见"列中的字段；`meta`、`answer`、`answer_format` 不进入任何发给 Planner 或 Observer 的消息（用 §5 的泄漏测试保证）。

### 4.2 Adapter 接口

建议放在 `MultiTest/bench_common/adapters/`，每个数据集一个文件，以 benchmark 名注册：

```python
class BenchAdapter:
    name: str                                         # "mma-bench", "avhbench", ...
    def prepare(self, raw_root, out_path, *, split_spec, seed) -> Manifest: ...
    def extract_answer(self, output_text: str, item) -> str | None: ...
    def score(self, pred, item) -> dict:               # {"correct": bool, ...}，或给 caption 等的分数
    def cells(self, item) -> dict:                     # 分析维度，例如 {"evidence": "heard", "condition": "swapped"}
    def metrics(self, records) -> dict:                # 数据集官方指标（Acc / F1 / Yes% …）+ 通用指标
```

- **MMA-Bench**：把 `prepare_mma_bench.py` 和 `score_mma_bench.py` 包装成 adapter。`meta.evidence`：音频题 → heard，视觉题 → seen，匹配题 → relation。
- **AVHBench**：
  - VdAH → heard；AdVH → seen；Matching → relation；Captioning → heard+seen，并且 `answer_format=free_text`；
  - `meta.condition` 由 Matching 标签反推（互换 / 原始）；
  - 其余沿用接入计划的 §3.1、§3.4、§3.5。
- **之后的数据集**：只需新增一个 adapter 文件；lenswalk 不改。

通用统计放在 `bench_common/stats.py`，与数据集无关：配对 McNemar、按 `cells` 分组、平衡准确率、Yes%、以及 Planner 声明的准确率（`evidence_needed` 对比 `meta.evidence`）。

### 4.3 通用运行器

- `run_mma.py` 泛化为 `bench_common/run_bench.py --benchmark <name>`：
  - 校验 manifest 的 `benchmark`；
  - 调用同一条推理命令；
  - 推理完成后调用 `adapter.score`。
- `supervise_mma.py` 和 `mma_preflight.py` 泛化为 `supervise_bench.py` / `preflight.py`。部署、健康检查、6 副本 preflight 本来就与数据集无关。
- profile 生成脚本只需改 `datasets` 和 `benchmark` 两项；同一个方法配置（例如 G1）可以原样用于所有数据集。
- `MultiTest/MMA_Bench` 下的旧入口保持冻结，用于复现已有运行。

## 5. 防止重新引入特调的检查（单元测试）

1. **Lint**：`generic_v1` 的规则、预诊断文本和 `vcs_av_generic_v1.yaml` 的工具描述中，不得出现以下内容：
   - 数据集名（MMA、AVHBench …）；
   - "Options:"；
   - "49"；
   - 任何已接入数据集的题面原句（从各 adapter 的模板列表自动收集）。
2. **代码路径断言**：`generic_v1` 下 mock 运行时，`question_kind` / `parse_options` 的调用次数为 0。
3. **泄漏测试**：mock 数据的 `meta` 中放入哨兵字符串，断言它不出现在任何 Planner 或 Observer 请求中。
4. **同一路径测试**：一个 mock 脚本里混合 MMA 风格、AVHBench 风格和普通视频问答三类题，用同一 profile 跑完，检查：
   - 声明被正确记录；
   - finish 推迟只由声明和证据触发。
5. **legacy 回归**：V6 / V7 / V8 的系统提示和工具 schema 的哈希不变。
6. 不运行 `tests/mock_inference_smoke.py`（它会删除 `results/`）。

## 6. 验证方案

| 步骤 | 内容 | 判定 |
|---|---|---|
| 1 | 修正版 V8 在 gp41 上跑 pilot150（已准备好） | 决定 M3 是否进入 G1：首轮空回复率回到约 2%，且总分不低于 V7 −2 |
| 2 | 实现 §3–§5，记为 **G1** | 单元测试和 mock 全部通过 |
| 3 | **开发集**：MMA pilot150 + AVHBench pilot（约 60 个视频、约 200 题，按 `group_id` 分层抽样）。规则措辞只能在这一步调整，最多两轮，每轮都记录 | 在 MMA pilot150 上，G1 相对 V6 无显著下降（例如不低于 −3/150，McNemar 不显著）；在 AVHBench pilot 上，G1 相对 M0 方向为正 |
| 4 | **冻结 G1**：记下 commit 和 profile 哈希 | — |
| 5 | **留出测试**（每个只跑一次）：MMA（建议用未用过的组新抽一个 test；test600 已经用于 V6 的最终评估，看过它的汇总结果，只作次要参考）、AVHBench test（剩余的是/否题） | 预先登记的主检验：G1 vs M0，各数据集分别做 McNemar，再做 Holm 校正 |
| 6 | **零调参外部验证**：至少一个设计期间完全没看过的音视频数据集（候选：Music-AVQA、AV-Odyssey、CMM 等，接入前确认许可和格式），加一个普通视频问答集（例如带音轨的 Video-MME 短视频子集），用来检查"不涉及音频的问题不受伤害" | 外部集上 G1 ≥ M0；普通问答集上无显著下降 |
| 7 | 消融（在开发集上做）：G1 去掉 finish 推迟、G1 去掉 M3 | 说明每个通用机制各自的贡献 |

每个数据集都按以下分组报告：
- 按 `meta.evidence`（heard / seen / relation …）；
- 按条件（原始 / 冲突）分开；
- 平衡准确率和 Yes%；
- Planner 声明的准确率；
- 每题轮数和耗时。

同时说明冲突比例对净收益的影响（参照 test600 上"原始视频占比约 71% 时持平"的分析）。

## 7. 实施顺序与改动文件

| 顺序 | 改动 | 文件 |
|---|---|---|
| A | 统一格式、adapter 接口、MMA adapter（包装现有脚本）、通用运行器 | `MultiTest/bench_common/`（新增）；`MMA_Bench` 旧入口不动 |
| B | `generic_v1` 规则、Planner 声明解析、通用 finish 推迟、预诊断去掉题型提示、推理循环内计分可关闭 | `utils/avdiag.py`、`eval/infer_bench_summ_vcs.py` |
| C | 通用工具配置 | `tool_configs/vcs_av_generic_v1.yaml`（新增） |
| D | §5 的测试 | `tests/test_avdiag_generic.py`、`tests/mock_avdiag_generic_smoke.py`（新增） |
| E | AVHBench adapter（数据准备、计分、单元格） | `MultiTest/bench_common/adapters/avhbench.py`；在 `AVHBench_接入计划.md` 中注明 §3.2–3.3 被本计划取代 |
| F | profile 生成（同一方法配置，跨数据集） | `MultiTest/bench_common/make_profiles.py` |
| G | §6 第 1、3–7 步的运行 | 需要 8 卡 ≥46 GB 的机器（gp41） |

A、B、C、D 之间没有运行依赖，可以并行写，但要在 D 全部通过后才进入 G。

## 8. 风险与需要事先说明的地方

- **通用化可能使 MMA 上的分数下降**：V6 的部分收益来自按 MMA 题型硬写的流程。§6 第 3 步的"无显著下降"是可以接受的代价；如果下降明显，说明那部分收益本来就依赖特调，应如实报告。
- **Planner 可能判断错题型**：例如把 AVHBench Matching 判成 seen。这正是要测的能力，用声明准确率来量化，不在程序里纠正。
- **finish 推迟依赖 Planner 如实填写 `evidence_basis`**：如果它为了跳过推迟而填 seen，会在声明准确率中表现出来，需要单独统计。
- **长视频的成本**：盲听和预诊断在长视频上的调用成本和覆盖率还没有测过，第二阶段需要单独评估。

## 9. 实施状态（2026-12-14）

**A–F 已完成**（全部未提交）；G（真实运行）尚未开始。

| 部分 | 内容 | 验证 |
|---|---|---|
| A | `MultiTest/bench_common/`：统一格式、adapter 接口与注册表、MMA adapter、通用计分 / 比较 / 统计、`inspect_av.py`、`run_bench.py`、`preflight.py`、`supervise_bench.py`，说明见该目录的 README | pilot150 转换后，题面、视频、打乱顺序与旧文件完全相同；V6/V7/V8 重新计分与旧计分器逐题一致（129/130/120）；`compare_runs` 复现了 V8 vs V7 的 +8 −18，p=0.0755；G1 profile 通过了 `run_bench --check` |
| B | `utils/avdiag.py` 的 `generic_v1`：通用规则、预诊断规则和请求（无题型提示）、`Evidence needed:` 解析、`evidence_basis` 规范化、通用 finish 推迟；`infer_bench_summ_vcs.py`：新的提示引用、`--inline_score`、AV-QA 文件只保留 agent 可见字段、声明与推迟的记录；`paper_benchmarks.verify_prepared` 接受 `lenswalk_av_qa_v1` | 见 D |
| C | `tool_configs/vcs_av_generic_v1.yaml`：在 v3 基础上，finish 增加必填的 `evidence_basis` 枚举 | 除 finish 外，schema 与 v3 完全相同 |
| D | `tests/test_avdiag_generic.py`（22 项）、`tests/mock_avdiag_generic_smoke.py`、`MultiTest/bench_common/tests/test_bench_common.py`（8 项） | 全部通过。原有的 `test_avdiag` / `test_qa_audio` 和三个 mock smoke 也全部通过 |

与 §3–§5 的差异：
- **adapter 方法名**：实现为 `prepare_rows / extract_answer / is_correct / is_scored / cells / sample_extra / metrics`。
- **MMA adapter 的数据来源**：从已有的 MMA prepared 文件转换，不重新解析原始标注，这样可以保证与旧运行逐题配对。
- **`answer` 字段**：保留在会话中，只用于记录，不会进入任何模型请求，泄漏测试中用哨兵值验证过。
- **运行范围**：`run_bench.py` 只运行 modified。
- **legacy 规则**：`question_kind` / `parse_options` 仍然保留，但只在 legacy 规则下调用；generic 路径下的调用次数由测试断言为 0。
- **legacy 回归基准**：哈希基于 2026-12-13 修正后的 M3（V8-fix），这一版本本身也还没有提交。
- **尚未验证的部分**：`preflight.py` 和 `supervise_bench.py` 还没有在真实部署中跑过。

**E、F（2026-12-14）**
- **E**：`bench_common/adapters/avhbench.py`。
  - dev 集 310 题、test 集 4982 题，按源视频组划分，两者没有重叠。
  - 数据中的问题题剔除了 10 道。
  - 计算论文的是/否指标，另按原始/互换分开统计。
  - AVHBench 接入计划中 §3.2、§3.3 已标注为作废。
  - 已知差异：互换视频上的 VdAH/AdVH 题几乎全是 "no"（dev 中 46/48）。所以在这一格里，"一律答 no"也能拿到高分，必须结合原始视频上的成绩和 Yes 比例一起看。
- **F**：`bench_common/make_profiles.py`，方法有 M0 / V1 / V6 / G1 / G1P，数据集有 mma-pilot150 / avh-dev / avh-test。
  - gp41 上共 15 个 profile，全部通过 `run_bench --check`。
  - M0/V1/V6 的方法设置与原 MMA profile 完全一致，由程序断言。
- **测试**：`bench_common/tests` 共 12 项，全部通过。
- **V6 在 AVHBench 上的表现需要注意**：V6 依赖 MMA 题面的正则，在 AVHBench 上题型会被识别错（例如 Matching 题会被当成 visual，不会触发封闭核实）。这正是"特调"的表现，可以直接作为对照组。

**G（dev 阶段，进行中）**
- **第 0 轮（2026-12-14，gp41）**：G1 在 MMA pilot150 上，修正标签 127/150，官方标签 113/150。与 V6 的 129、V7 的 130 无显著差异（p=0.81 / 0.65）。
  - 问题：Planner 首轮空回复 126/150，全部轮次 528/658；`Evidence needed:` 只声明了 7/150。V6/V7 首轮空回复为 0/150。
  - 判断：凡是要求"在 THINK 里写一行"的规则（M3、G1 第 0 条），Planner 都会跳过 THINK，直接调用工具。
- **第 1 轮措辞调整（2026-12-22，gp40）**：
  - 第 0 条：改为每次调用工具前必须先写文字；首轮回复以 `Evidence needed:` 行开头，并附一句理由。
  - 预诊断说明：从"first THINK step"改为"first reply"。
  - 第 6 条：finish 前先写一段简短的证据总结。
  - 第 0 轮的原文保存在 run 快照 20261214_055809_gp41 中。
  - 运行脚本：`bench_common/scripts/run_G_tune1_gp40.sh`。依次运行 G1 MMA → 检查门槛（首轮空回复率 ≤ 50%）→ G1 avh-dev → G1P avh-dev。
  - 注意：gp40 是 RTX A6000，gp41 是 A40。第 0 轮与第 1 轮的硬件不同。
  - **结果**：MMA pilot150 上 131/150（V7 → G1r1 +10 −9，p=1.0）；首轮空回复 0/150，`Evidence needed` 声明 150/150、一致率 1.00。门槛检查通过。AVHBench dev 的两次运行因 GPU 被他人占用而推迟，等显卡空闲后自动继续。
  - **AVHBench dev**：G1 258/310，G1P 264/310（+26 −20，p=0.46）。共同短板是原始视频上的 Matching 题（约 2/3）；G1P 在原始视频上的预诊断 conflict 误报率为 94/198。M0/V1/V6 对照尚未运行。
- **第 2 轮（2026-12-23）**：预诊断改为 P1（描述式盲听提问）+ P2（不看问题、每段视频判断一次的 v2 标准）+ P4（判断只作为假设）。离线回放后误报明显下降，但完整运行后：AVH dev 上 G1P 为 262（G1 为 258，第 1 轮的 G1P 为 264），MMA pilot150 上 G1P 为 125（G1 为 131），差异均不显著。两轮调整已用完，建议冻结 G1，G1P 作为效率变体报告。
- **冻结（2026-12-23）**：G1 被冻结为主方法（用户确认），说明文档为 `docs/AVDIAG_G1_METHOD.md`，冻结测试为 `test_g1_frozen`。
