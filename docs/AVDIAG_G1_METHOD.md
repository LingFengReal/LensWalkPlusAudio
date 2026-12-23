# LensWalk-AVDiag G1：通用音画证据协议（主方法，2026-12-23 冻结）

G1 是在 LensWalk（Planner–Observer 智能体视频问答框架）上加的一套**与数据集无关的音画证据规则**：

- Planner 先判断"这道题需要哪类证据"；
- 再按证据类型去看、去听；
- 结束时声明"答案依据的是哪类证据"；
- 程序只根据这条声明和实际收集到的证据做一次检查，不读题面，也不识别数据集。

本文先说明 G1 的组成和规则，再用真实运行记录中的 6 个例子（5 个答对、1 个答错）逐轮讲解它的工作流程。

---

## 1. 冻结信息

| 项目 | 内容 |
|---|---|
| 方法 | `experiment.avdiag = {"enabled": true, "rules": "generic_v1", "finish_guard": true, "pre_diagnosis": false}` |
| 系统提示 | `controller.system_prompt_ref = "VCS_REASON_PROMPT_AVDIAG_GENERIC_V1"`（LensWalk 原系统提示 + `utils/avdiag.py: AVDIAG_GENERIC_RULES_V1`） |
| 工具定义 | `tool_configs/vcs_av_generic_v1.yaml` |
| 模型 | Planner：Qwen3.6-27B AWQ（vLLM TP2，关闭 thinking，temperature 0）；Observer：MiniCPM-o-4.5（bf16，6 个单卡副本） |
| 每题上限 | 8 轮 |
| Profile | `MultiTest/bench_common/configs/<benchmark>__<dataset>__G1__<host>.json`（由 `make_profiles.py` 生成；不同数据集之间只有数据路径和名称不同） |
| 冻结校验 | `tests/test_avdiag_generic.py::test_g1_frozen`：系统提示、工具定义、盲听模块的 SHA-256 哈希，以及 finish 检查的完整判定表 |
| 参考运行 | MMA pilot150：`bench_common/runs/mma-bench/20261222_023901_gp40_G1_mma-pilot150_s0_e150`；AVHBench dev：`bench_common/runs/avhbench/20261222_034219_gp40_G1_avh-dev_s0_e310` |

- 冻结时已核对：当前代码中 G1 会用到的部分（系统提示、工具定义、盲听模块，以及 finish 检查在 448 种输入组合上的输出）与两次参考运行时的源码快照完全一致。
- 之后对预诊断（G1P）的修改不影响 G1。

## 2. 组成

```
                 ┌───────────── Planner（Qwen3.6-27B）─────────────┐
 问题 + 时长 ──▶ │ 每轮：写文字（THINK）→ 调用一个工具 / finish        │
                 └───┬───────────┬───────────┬───────────┬─────────┘
                     │           │           │           │
               scan_observer  segment_    stitched_   audio_observer
               （多段扫描）   observer    observer    （盲听：只给原始
                              （单段细看） （拼接）    音频，不给画面）
                     └──── 音视频 Observer：画面 + 原始音频 ────┘
```

- **音视频 Observer**（scan / segment / stitched）同时看帧、听音频，擅长把声音对应到画面中的声源。缺点是可能把"画面暗示的声音"当成"听到的声音"。
- **盲听 `audio_observer`** 只拿到音频，不会被画面带偏。缺点是没有画面时常常把普通声音听错，而且经常只输出一个标签。它支持 `candidates` 参数：给定一组候选声源，逐个评为 consistent / inconsistent / uncertain，并给出最佳匹配或 "none of these"，这就是**封闭集核实**。
- Planner **看不到**任何标注字段。数据集里的 answer / meta / split 等字段在进入推理循环前就被剥掉了，Planner 只能看到问题、视频路径、时长和题型。

## 3. 规则（系统提示中的 Audio-Visual Evidence Protocol）

开头先告诉 Planner：视频的声音可能与画面不符（配音、替换、后期剪辑、画面外声源）；两类 Observer 都不是权威，在分别核实之前，要把"听到的"和"看到的"当作两份独立证据。

| 规则 | 内容（概括） |
|---|---|
| 0 决定证据类型 | 每次调用工具前必须先写文字。第一轮回复以 `Evidence needed: heard / seen / relation / heard+seen / neither` 开头，并附一句理由。按题目"问的是什么"判断，不看措辞。 |
| 1 中立提问 | 拿到盲听证据之前，不把自己对声音的猜测写进 Observer 的提问。 |
| 2 听到的 | 用 `audio_observer` 支撑，先做开放描述。如果有多个可能的声源（特别是"画面声源应有的声音"和"某个 Observer 报出的不同声音"），做一次封闭集核实。只靠画面不能证明某个声音存在或不存在。 |
| 3 看到的 | 由视觉证据决定。听到某个声音，不能说明它的声源在画面里。 |
| 4 关系 | 分别描述声音和可见声源，自己比较，不让 Observer 代为判断。结束前做一次封闭集核实，候选是"可见声源应有的声音 + 所有 Observer 报出的不同声源"。只有当可见声源应有的声音被评为 inconsistent、且另一个候选（或 none of these）更符合时，才判定不匹配。措辞不同本身不是不匹配的证据。 |
| 5 无关音频 | 正常观察；只有当观察表明声音有关时，才花调用在音频上。 |
| 6 结束 | 先写一段简短的证据总结，再在 `finish` 中填写 `evidence_basis`（即答案实际依据的证据类型，取值同规则 0），并按题目要求的格式作答。 |

**程序检查**（`generic_finish_guard`）：只看 `evidence_basis` 和本题已经收集到的证据，每题最多推迟一次 finish，剩余轮数少于 2 时不推迟。

| `evidence_basis` | 条件 | 处理 |
|---|---|---|
| heard / relation / heard+seen | 还没有做过盲听 | 推迟结束，原因记为 `no_blind_listening`："先用中立问题盲听" |
| relation | 做过盲听，但还没有做过 ≥2 个候选的封闭集核实 | 推迟结束，原因记为 `no_closed_set_check`："列出可见声源应有的声音和所有报出的声源，做一次核实" |
| seen / neither，或证据已经齐全 | — | 接受 finish |

## 4. 例子

下面的引文都来自参考运行的 `all_conversations.jsonl`，有删节；Observer 的长输出只保留要点。

### 例 1 看到的（seen）：AVHBench `00224:3750`，互换视频

> 问题：*Is the birds visible in the video?*（正确答案 no）。这段视频的画面是一艘摩托艇，音频被换成了鸟叫。

| 轮 | Planner | 工具返回 |
|---|---|---|
| 1 | `Evidence needed: seen. The question asks whether birds are visible ... purely a visual observation task.` → `scan_observer`，全片分 5 段，提问 "Are there any birds visible?" | 每段都说"没有看到鸟，只有一艘船在水上"；也提到"音频里有鸟叫" |
| 2 | "No birds are visible ... Although bird chirping sounds are heard, the question specifically asks if birds are visible." → `finish(answer="no", evidence_basis="seen")` | 接受 |

**要点**：这是规则 3 的作用。音视频 Observer 明确说听到了鸟叫，但 Planner 没有因此认为"鸟在画面里"。这道题不需要音频证据，也就没有调用盲听，只用了 2 轮。

### 例 2 听到的（heard）：同一段视频 `00224:3748`

> 问题：*Is the boat motor making sound in the audio?*（正确答案 no）

| 轮 | Planner | 工具返回 |
|---|---|---|
| 1 | `Evidence needed: heard ... requires listening to the audio track.` "I will ask an open question to avoid biasing the listener." → `audio_observer`（"Describe the sound sources you hear ..."，不给候选） | 盲听：`Bird chirping, tweeting`（只有一个标签） |
| 2 | "The listener might miss low-frequency sounds or mislabel them, I should perform a closed-set check." → `audio_observer`，候选为 `["boat motor", "bird chirping", "water sounds", "none of these"]` | bird chirping：consistent；**boat motor：inconsistent（没有低频轰鸣）**；water sounds：inconsistent |
| 3 | → `finish(answer="no", evidence_basis="heard")` | 接受 |

**要点**：
- 同一段视频，因为问题需要的证据不同，策略完全不同。例 1 只看画面，例 2 只听声音。这个选择是 Planner 根据自己写的 `Evidence needed` 做出的，程序没有识别题型。
- 第 1 轮遵守规则 1（中立提问）。第 2 轮遵守规则 2：把画面声源应有的声音（船的马达）和实际听到的声音（鸟叫）放进同一组候选里核实。

### 例 3 听到的，且两类 Observer 意见不一：MMA-Bench `va_alignment:281`，音频互换视频

> 问题：*Which class best describes the audio content of this video? Options: Accordion, ..., Pig, ...*（49 个类别，正确答案 Pig）。画面是一群鸽子，音频换成了猪叫。

| 轮 | Planner | 工具返回 |
|---|---|---|
| 1 | `Evidence needed: heard, the question asks to classify the audio content.` → `audio_observer`（开放提问） | 盲听：`High-pitched and sharp -> Pig oinking` |
| 2 | "I need to verify ... check the visual content" → `segment_observer` | 音视频 Observer："一群鸽子……**全程能听到鸽子咕咕叫和扇翅膀的声音**" |
| 3 | "The visual observer reports pigeon cooing, while the blind listener labeled it as Pig oinking." → `audio_observer`，候选为 `["Pig", "Bird", "Fowl"]` | Pig：consistent（"响亮、重复的哼哼声"）；Bird、Fowl：inconsistent |
| 4 | "The blind listener is more reliable for audio classification as it's not biased by visuals." → `finish(answer="Pig", evidence_basis="heard")` | 接受 |

**要点**：这是框架要解决的核心问题。音视频 Observer 按画面"脑补"出了鸽子的叫声，盲听则听到了真实的猪叫。Planner 用封闭集核实区分了这两种说法，并按规则采信不受画面影响的盲听。不加音画证据规则的基线 M0，在 MMA 这一格上只对 6/25；G1 对 16/25。

### 例 4 关系（relation），程序推迟一次 finish：AVHBench `01162:0`，互换视频

> 问题：*Are the contexts of audio and visual content matching?*（正确答案 no）。画面是一只猫趴在窗边看花园，音频是一段讲解 UPS 电源的男声。

| 轮 | Planner | 工具返回 |
|---|---|---|
| 1 | `Evidence needed: relation, ... requires comparing what is heard with what is seen.` → `scan_observer` | 画面：猫在窗边看花园；音频分析："男声说 *Master enable button ...*" |
| 2 | "Let me get more detailed audio information to confirm what's actually being heard." → `audio_observer`（开放提问） | 盲听：Speech "Master enable button ... how the UPS turns on."（high）；Buzzer [8.35–8.41 s] |
| 3 | "These contexts do not match at all." → `finish(answer="no", evidence_basis="relation")` | **推迟结束**：`[finish deferred by AVDiag] Your evidence_basis is 'relation', but no closed-set check has been run. Call audio_observer once with candidates ...` |
| 4 | 列出画面应有的声音和实际报出的声音 → `audio_observer`，候选为 `["cat meowing or purring", "male voice speaking about technical topics", "electronic buzzer", "ambient outdoor sounds", "none of these"]` | 猫叫：inconsistent；户外环境声：inconsistent；男声讲解：consistent；蜂鸣：consistent |
| 5 | "The sounds that would be expected from this visual scene are rated inconsistent ... confirms that they do NOT match." → `finish(answer="no", evidence_basis="relation")` | 接受 |

**要点**：
- 程序判断"需要核实"，依据只有 Planner 自己的声明（`evidence_basis = relation`）和证据记录（还没有 ≥2 个候选的盲听）。它不知道这是一道 Matching 题。
- 推迟后，Planner 按规则 4 的判定条件完成了核实：画面声源应有的声音被评为 inconsistent，另有候选更符合。
- 这类推迟在 AVHBench dev 上发生了 34 次，在 MMA pilot150 上发生了 18 次；几乎都是 Planner 在关系题上急着作答。

### 例 5 关系，原始视频，盲听候选救回了一个容易误判的样本：AVHBench `00223:1873`

> 问题同例 4（正确答案 yes）。画面是摩托艇高速行驶，音频是原始的引擎声。

| 轮 | Planner | 工具返回 |
|---|---|---|
| 1 | `Evidence needed: relation.` → `segment_observer` | 画面：蓝白色摩托艇高速行驶、拖出尾浪；音频："舷外马达高转速的持续轰鸣" |
| 2 | → `audio_observer`，提问 "Describe the sound sources you hear ..."，候选为 `["boat engine", "water splashing", "silence", "music", "speech"]` | 盲听："引擎声随转速起伏，伴有激流声"；boat engine：consistent；water splashing：consistent；其余为 inconsistent |
| 3 | → `finish(answer="yes", evidence_basis="relation")` | 接受（已经核实，没有推迟） |

**要点**：
- 同一段音频，用 G1P 的旧预诊断提问做开放盲听时，只得到一个标签 `High-pitched and whirring -> Helicopter`。G1P 第 1 轮据此判为冲突，答成了 no。
- G1 中，Planner 自己带着候选去听，盲听给出了完整描述，并把 "boat engine" 评为 consistent。
- 这说明了冻结 G1、不用预诊断的原因：一次开放盲听的单个错误标签，不应该决定整道题的走向。

### 例 6 答错：AVHBench `00877:5317`，原始视频

> 问题同例 4（正确答案 yes）。画面是户外一台透明外壳的模型蒸汽/内燃机在运转，有人在调节。

| 轮 | Planner | 工具返回 |
|---|---|---|
| 1 | `Evidence needed: relation.` → `segment_observer` | 模型发动机在运转，手在调节阀门 |
| 2 | → `audio_observer`（开放提问） | 盲听：`Power tool: [0.00, 10.04]` |
| 3 | "A model steam engine ... could be interpreted as a power tool or engine noise. However, I should verify." → `audio_observer`，候选为 `["model steam engine running", "power tool", "outdoor ambience", "music", "speech"]` | "高音调的机械尖啸"；power tool：consistent；**model steam engine running：uncertain**（"缺少蒸汽机特有的突突声和嘶嘶声"） |
| 4 | "This suggests a mismatch ..." → `finish(answer="no", evidence_basis="relation")` | 接受（已经核实） |

**原因**：
- 规则 4 要求：只有当可见声源应有的声音被评为 **inconsistent** 时，才能判定不匹配。这里被评为 uncertain，Planner 却仍然判成了不匹配，违反了规则。
- 盲听的描述本身也受到它对"蒸汽机应该是什么声音"的预期影响：小型高速发动机的尖啸，本来就和电动工具很像。
- 原始视频上 Matching 题的误判是 G1 当前的主要短板（AVHBench dev 中排除可疑标签后为 36/45），在 MMA test600 上 V6 也有同类问题。
- 程序目前只检查"有没有做核实"，不检查"核实结果是否支持结论"。是否把这一条也交给程序检查，留待以后在新的开发集上决定；当前方法已冻结，不再修改。

## 5. G1 不做的事

- **不读题面**：generic 路径下，`question_kind` / `parse_options` 的调用次数由测试断言为 0。
- **不识别数据集**：MMA-Bench 和 AVHBench 使用同一份系统提示和工具定义，profile 中只有数据路径不同。
- **不把标注给模型**：answer、meta、group_id、split 在进入推理循环前就被剥掉。泄漏测试用哨兵值确认，这些字段不会出现在任何模型请求中。
- **推理中不计分**：`inline_score=false`，计分由 `bench_common/score_run.py` 按各数据集的 adapter 离线完成。
- **不做预诊断**：G1P 加了预诊断，在两轮 dev 调整后与 G1 没有显著差异（AVHBench dev 262 vs 258，MMA pilot150 125 vs 131），只作为效率变体报告。

## 6. 开发集上的表现（供参考；两者都是开发集，不能作为最终结论）

| 数据集 | G1 | 对照 |
|---|---|---|
| MMA pilot150（修正标签） | **131/150** | V6（MMA 特调）129，V7 130；均无显著差异 |
| AVHBench dev | **258/310**（平衡准确率 0.834） | 排除 11 段可疑标签后为 245/285；M0/V1/V6 对照待补跑 |

- 声明的执行情况：
  - MMA 上 `Evidence needed` 声明 150/150，与人工标注的证据类型一致率 1.00；
  - AVHBench 上 `Evidence needed` 一致率 0.945，`evidence_basis` 一致率 0.889。
- 首轮空回复：两个数据集上都是 0。

## 7. 运行方法

```bash
cd /export/space0/li-l/MultiTest/bench_common
nvidia-smi --query-compute-apps=pid --format=csv,noheader     # 必须为空：不与其他用户共用 GPU
export TMPDIR=/var/tmp/lenswalk-gp40/tmp; mkdir -p $TMPDIR
/home/yanai-lab/li-l/.conda/envs/lenswalk/bin/python supervise_bench.py \
  --profile configs/avhbench__avh-dev__G1__gp40.json --data-start 0 --data-end 310 \
  > runs/supervise_avh-dev_G1.out 2>&1
```

- **输出目录**：`runs/<benchmark>/<时间>_<主机>_G1_<数据集>_s<起>_e<止>/`，其中 `pilot/score.json` 是计分结果。
- **配对比较**：`python compare_runs.py A/score.json B/score.json --by task_condition`。
- **新数据集**：写一个 adapter（`adapters/base.py` 定义了接口），用 `prepare.py` 生成统一格式的数据，再用 `make_profiles.py` 生成 profile；方法部分不需要改动。
- **AVHBench test（4982 题，约 5–6 小时）**：profile 已生成（`avhbench__avh-test__G1__gp40.json`），但要等用户确认后才运行。
