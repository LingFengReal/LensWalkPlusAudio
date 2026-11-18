# LensWalk 音画冲突测试接入

本次改造对应 `MultiTest` 中的两份方案。原有 QA 入口和本地改动继续保留，
新增 `avid/`、`eval/infer_avid.py`、`eval/evaluate_avid.py` 与两套配置。
新入口通过 `VCSDispatcher` 的可选 `evidence_runtime` 接入原有三种工具名称及区间校验。

## 已实现的测试设置

| 模式 | 输入和策略 |
|---|---|
| B0 | 仅视频帧的视觉迁移对照；不发送音频，允许明确弃答 |
| B1 | 同一规划器主动选择 scan / segment / stitched，观察器接收画面与原始波形 |
| B2 | 代码按视频时长预定均匀窗口，再由与 B1 相同的规划器完成最终判断 |
| B3 | 与 B1 相同的感知接口和工具；每次取证前必须记录结构化冲突假设、反证和核验目标 |

B0 是 AVID 任务适配后的视觉对照，不代表原论文 benchmark 复现。
B1 与 B3 的差异是诊断状态和策略提示，不增加音频专用工具。
新任务关闭字幕、主体注册表、额外初始帧和强制 stitched 汇总。
运行串行，每视频一个共享预算账本；扫描展开前预留全部底层请求预算。

## 环境

使用 Python 3.10 或 3.11、系统 `ffmpeg` / `ffprobe`，以及项目的 AVID 可选依赖：

```bash
cd /export/space0/li-l/lenswalk
python -m pip install -e '.[avid,dev]'
```

默认 PATH 中的旧版 Python 不适合本任务。本次验证使用的独立测试环境为：

```bash
AVID_PYTHON=/var/tmp/lenswalk-avid-venv/bin/python
"$AVID_PYTHON" -m pytest tests/test_avid.py tests/test_reproduction_guards.py -q
```

该环境复用了主机现有 LensWalk Python 3.10 环境，并增加 PyAV、pytest。
它不是规划器或观察器的 GPU 服务环境；`/var/tmp` 环境也不保证跨主机保留。

## 数据检查

支持单对象 JSON、对象数组 JSON 和 JSONL，也支持引号包围的文件 glob。
必需字段是 `qa_id`（或 `id`）、`video_path` 和 `ground_truth` 对象。
相对视频路径以 `--media-root` 为根目录；已有扩展名原样保留，不追加 `.mp4`。

```bash
AVID_PYTHON=/var/tmp/lenswalk-avid-venv/bin/python
AVID_DATA=/path/to/AVID/data
"$AVID_PYTHON" -m avid.cli check \
  --annotations "$AVID_DATA/annotations/test_segments.jsonl" \
  --media-root "$AVID_DATA" --task segment --limit 8 \
  --output results/avid_preflight.json
```

检查每条记录的标注格式、解码、音轨、开头和末尾短窗口。
检查失败会写入报告，并返回非零退出码；视觉对照可加 `--visual-only`。
`qa_id`、原始路径和完整 GT 只保留在数据/日志/评测侧。
模型可见输入只有哈希中性 ID、媒体时长、预算和实际取证结果；标注中的问题也不发送给模型。

可选的同源划分：

```bash
"$AVID_PYTHON" -m avid.cli split \
  --annotations "$AVID_DATA/annotations/train_fullvideo.jsonl" \
  --media-root "$AVID_DATA" --seed 42 --dev-fraction 0.2 \
  --output results/avid_source_split.json
```

优先读取 `source_id` / `source_video_id` / `original_video_id`；否则按官方
`neg_full_*`、`pos_full_*`、`neg_*_<segment>` ID 约定推断，并在清单中标记。
这提供确定性的同源分组划分，**没有实现按类别/时长的分层优化**。
正式实验应核验推断的分组、类别比例与版本清单，再冻结子集。

## 启动服务

规划器继续使用 `MultiTest/deploy/qwen38`，观察器优先使用 MiniCPM。
主机环境重建和权重加载按对应部署目录的 `install.sh`、README 执行。
两个服务分别在独立终端启动：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 /export/space0/li-l/MultiTest/deploy/qwen38/serve.sh
MINICPM_GPU=4 /export/space0/li-l/MultiTest/deploy/minicpm45/serve.sh
```

本次同步修改了 MiniCPM 的 `server.py`：`/observe` 新增准备好的多帧 `video` / `av`
请求，传入 JPEG、原始 PTS、明确窗口和 16 kHz WAV；旧 text / image / audio / av 路径保留。
服务复用 `avid/minicpm_input.py`，不再固定 1 fps，也不重新打开完整原视频。
处理器包装器记录实际输入 token、图片块与音频 token，并在超过 8192 输入 token 时拒绝请求，
避免原处理器静默截断。该修改要求重启原有 MiniCPM 服务。

比较 Omni 时停止 MiniCPM，再启动：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 /export/space0/li-l/MultiTest/deploy/qwen3omni/serve.sh
```

Omni 启动脚本已支持从环境覆盖 GPU，默认 4–7；允许每请求最多 8 张已采样图片和一条音频。
AVID client 发送显式图片与波形，**不发送完整原视频的 `video_url`**。
因此配置中 `use_audio_in_video=false`：音频是独立的 `audio_url` 输入，不需要从视频二次提取。
帧和音频共享原时间轴，提示携带各自时间映射。
现有 vLLM 兼容插件保留；实际加载和该组合输入的服务兼容性仍需在重建后的服务上验收。
没有服务端输入审计的 Omni 请求标记为 `server_input_confirmed=false`，不能当作已经确认模型内部帧/音频用量。

## 推理

```bash
"$AVID_PYTHON" -m avid.cli infer \
  --annotations "$AVID_DATA/annotations/test_segments.jsonl" \
  --media-root "$AVID_DATA" --mode B1 --limit 8 \
  --config tool_configs/avid_minicpm.yaml \
  --output-dir results/avid_segment_B1
```

同样命令替换 `--mode B0/B2/B3`，并为每个模式使用不同输出目录。
Omni 使用 `--config tool_configs/avid_qwen_omni.yaml`。
`OPENAI_BASE_URL/OPENAI_API_KEY` 覆盖规划器地址/密钥，
`TOOL_OPENAI_BASE_URL/TOOL_OPENAI_API_KEY` 覆盖观察器地址/密钥。
切换观察器时应清除之前遗留的地址环境变量。
模型名、Thinking 参数、输出预算和超时均显式放在 YAML 中，不按模型名猜测。

Full-Video 开发实验只需换为 `train_fullvideo.jsonl`，再加：

```text
--split-manifest results/avid_source_split.json --split dev
```

配置默认每窗口最多 8 秒 / 8 帧，共 256 帧、256 音频秒、32 次底层观察调用。
B2 默认 32 个均匀窗口；短于窗口的视频只观察一次。
同一区间重复读取会再次计费，默认不缓存、不重试。
`sampling.retries` 大于零时预留所有重试的最坏预算；不会在重试时绕过预算。
`max_total_frames` 同时限制展开后的工具总帧数。
上下文和显存不够时先缩短窗口或减少每窗口帧数，并重新冻结各模式共同使用的预算。

每个运行目录包含：

- `manifest.json`：配置、代码摘要、样本清单、旁路输入开关；不写 API 密钥。
- `samples/sample_*.json`：完整预测、原始输出、规划轨迹、观察器审计、状态和成本。
- `predictions.jsonl`：本次选定样本的完整推理结果，可直接用于离线评分。

`--resume` 跳过已成功完成或明确弃答的样本，失败样本重新执行一个独立尝试。
原尝试的完整轨迹保留在 `previous_attempts`，评分汇总所有尝试成本及 `attempt_statuses`；
预算上限按单次尝试执行，恢复后的总成本可能高于一次尝试的上限。
恢复时校验代码、配置、媒体文件大小/修改时间和 B2 预计算观察内容。
这不是任意中间轮次 checkpoint。数据/配置变化时使用新目录。

## B2 分阶段执行

```bash
"$AVID_PYTHON" -m avid.cli infer \
  --annotations "$AVID_DATA/annotations/test_fullvideo.jsonl" \
  --media-root "$AVID_DATA" --mode B2 --phase observe --limit 4 \
  --config tool_configs/avid_minicpm.yaml --output-dir results/avid_B2_observe

"$AVID_PYTHON" -m avid.cli infer \
  --annotations "$AVID_DATA/annotations/test_fullvideo.jsonl" \
  --media-root "$AVID_DATA" --mode B2 --phase summarize --limit 4 \
  --observations results/avid_B2_observe/predictions.jsonl \
  --config tool_configs/avid_minicpm.yaml --output-dir results/avid_B2_summary
```

第一阶段只需要观察器；第二阶段只需要规划器。
第二阶段验证观察配置与媒体未变，并单独保存 `precomputed_budget`。
评分汇总两阶段成本，不能把预计算成本当成零。同一预计算观察在失败后再次汇总时，
按证据 ID 去重计费；新的规划器调用照常累计。

## 离线评测与官方格式

```bash
"$AVID_PYTHON" -m avid.cli evaluate \
  --annotations "$AVID_DATA/annotations/test_segments.jsonl" \
  --media-root "$AVID_DATA" --task segment --limit 8 \
  --predictions results/avid_segment_B1/predictions.jsonl \
  --output results/avid_segment_B1/metrics.json \
  --official-dir results/avid_segment_B1/official
```

Full-Video 使用 `--task fullvideo` 和对应完整视频标注。
评分的样本选择必须与推理一致；缺失预测会计为失败，不能静默删除。
`status` 区分 `ok`、`insufficient_evidence`、`media_error`、`model_error`、
`parse_error`、`turn_limit`、`runtime_error`；失败和弃答不会变成正常预测。
严格校验布尔类型、多事件、合法类别、事件与视频边界。
官方 GT 时间按 0.1 秒精度发布，部分端点还与发布视频存在更大的尾部差异。
检查和评分保留原始 GT 时间区间，将差异记录为 `annotation_timing_warnings`，
避免改写官方指标的参照区间。`check --strict-gt-bounds` 可将超过 0.1 秒的差异视为检查失败。
模型预测仍必须落在实际视频时长以内。

补充指标包含检测 Accuracy / Balanced Accuracy / 异常 Recall / 正常 FPR、
失败与弃答率、一对一最大匹配的事件 P/R/F1（默认 IoU=0.5）、类别匹配事件指标、
逐类事件指标和匹配事件混淆矩阵。完整视频 GT 缺少类别时，不虚构分类标签；
分类指标的可评样本数单独记录。
失败/弃答作为 Accuracy 分母中的错误；正常 FPR 只统计明确误报，
正常失败数另列，因此有失败时不能直接把 `1-FPR` 当成 specificity。

导出的 `*_result.json` 包含官方 `exists`、`inconsistencies` 或
`injection_type/inconsistency_point`，以及 Full-Video `pred_metrics[].iou`。
官方脚本依赖 `neg_/pos_` ID 前缀；导出器检查它与显式 GT 一致。
官方参考的“每个预测寻找最佳 GT”匹配及条件化分母与端到端一对一指标分开保存。
可运行官方 `eval_iou.py` / `eval_statistics.py` 汇总结构指标。
文本 BLEU/METEOR/ROUGE、embedding/SODA 等**尚未计算**，也没有填入伪造的零分；
需按锁定版本的官方流程另行离线打分。正式使用前核对脚本是否把缺失文本指标显示成默认零。

对齐依据：[AVID 官方 README](https://github.com/czx1220/AVID-bench)、
[Full-Video 参考推理与逐样本评分](https://github.com/czx1220/AVID-bench/blob/main/evaluation/fullvideo/test_model_qwen3omni.py)、
[官方 IoU 汇总](https://github.com/czx1220/AVID-bench/blob/main/evaluation/fullvideo/eval_iou.py)。

## 时间映射和成本口径

PyAV 按共同容器原点解码，帧与实际 PTS 成对返回；保留音频流起点和既有偏移。
转为 mono / 16 kHz 不进行同步校正或时长拉伸。缺失声轨报错；真实流间空隙用零填充，
并明确记录可用原始音频区间和 padding。整段落在声轨覆盖范围外的窗口也会标明无原始音频证据。
末尾不足一秒的音频保留；不足一帧但仍显示上一帧的窗口保留该帧真实 PTS 和裁剪后的显示区间。
不连续 stitched 区间分别请求，模型不会接收未标记的音轨拼接接缝。

`sampled_frames_count/audio_seconds/observer_calls` 是**实际提交**的输入累计量，
包括失败请求和重试；`unique_*` 是原时间轴上的去重覆盖。
离线汇总在同一视频的全部尝试之间再次去重，不把恢复运行的重复区间当成新增覆盖。
`confirmed_*` 仅统计服务明确确认过的输入量，`unconfirmed_submissions` 反映仍无法确认的请求。
MiniCPM 另外记录处理器图片块和 token；Omni 未确认时不伪称内部用量已测得。
失败请求是否在服务器完成计算可能未知，采用提交即计费的保守策略。
没有 API 费用或缺失 usage 时不推算价格；已有 usage 和延迟保留在日志中。

## 本次验收的边界

自动测试使用合成视频、实际解码与本地 HTTP 模拟服务，验证音轨变化、视觉对照、流偏移、
尾段、三种工具展开、预算/并发预留、重试、B0–B3 循环、B2 分阶段、CLI 恢复和评分。
这证明工程接口可运行，**不代表真实模型准确率、GPU 双服务驻留或官方数据实验已经完成**。
当前还需要准备 AVID 数据、重建并启动模型服务，完成真实 Segment 小样本与 Full-Video 开发实验。
