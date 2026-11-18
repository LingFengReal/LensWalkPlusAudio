# LensWalk 原论文 Video QA 数据入口

本入口对应仓库内论文 §4.1、Appendix B.2 的六个主测试设置。它沿用原 QA 的 Planner–Observer loop，不使用 AVID 的冲突发现任务、八类事件答案或 B0–B3 提示词。

| `--dataset` | 原始标注 | 默认筛选与处理 |
|---|---|---|
| `egoschema` | questions / validation JSON；可另给 subset_answers.json | 公布答案的 500 题；option0–4 与 0-based 答案转换为 A–E |
| `mmvu` | **yale-nlp/MMVU** validation JSON | 只取 625 条 multiple-choice，去掉 375 条 open-ended；不将 rationale / knowledge 输入模型 |
| `video-mme` | JSON / JSONL / Parquet，flat 或嵌套 questions | 只取 long：900 题、300 视频；不输入 subtitle 或 raw audio |
| `longvideobench` | lvb_val.json | duration 900–3600 秒；candidates / correct_choice 转换；ASR 时间减去 starting_timestamp_for_subtitles 后裁到片段内 |
| `video-mmmu` | JSON / JSONL / Parquet | multiple-choice；保留所有选项（可到 J）与题目图片；支持官方学科目录，或显式 video_path |
| `lvbench` | video_info.meta.jsonl | 将 103 个 video 下的 qa 展开为 1,549 题；保留题目内嵌选项，不将 time_reference 当提示输入 |

JSON / JSONL 也可用 gzip。Parquet 需 `pip install -e '.[benchmarks]'`。标准化输出必须以 `.jsonl` 结尾；原始源字段不能满足接口时明确报错，不猜测答案编号。

使用 Python 3.10 / 3.11 环境。当前主机默认 Python 版本过旧；本次检查使用 `/var/tmp/lenswalk-paper-venv/bin/python`，执行下述示例时需用该环境的 Python 或等价环境。它只是 CPU 测试环境，不是重建后的 GPU 服务环境，且 `/var/tmp` 不保证跨主机保留。

## 准备与预检

```bash
cd /export/space0/li-l/lenswalk
PYTHONPATH=. python eval/prepare_paper_benchmarks.py --list

PYTHONPATH=. python eval/prepare_paper_benchmarks.py \
  --dataset egoschema \
  --annotations dataset/EgoSchema/egoschema_val.json \
  --video-root dataset/EgoSchema/sample_500 \
  --probe \
  --output /path/to/new_run/egoschema_val500.jsonl
```

需要独立答案文件时加 `--answers subset_answers.json`。其 key 用于限定公开的 500 题。多个分片标注可在 `--annotations` 后列出；重复 question ID 会报错。

每条媒体必须存在且非空。`--probe` 对每个唯一视频检查 stream 和真实 duration；这不是全视频逐帧解码验收。不需要视频包含音轨。缺媒体时整个准备步骤失败并报告示例，不静默变成一个更小的 benchmark。prepared file 与 manifest 不覆盖已有文件。

输出包括标准 QA JSONL、同名 `.manifest.json`，以及 LongVideoBench 必要的 normalized ASR assets。manifest 记录源 annotation SHA-256、输出 SHA-256、题数、唯一视频数、媒体 size / mtime、ASR hash 和是否达到论文题数。media size / mtime 是变化检测，不等同于逐视频内容 hash。

原 QA 推理入口会验证这些 prepared manifest；QA、媒体指纹或 ASR 改变时拒绝运行。实际 `paper_manifest` 也写入该次 `run_settings.json`。数据量不够论文范围时保留子集身份，不将子集称作全量成绩。

## 模型接口与 QA 运行

Planner 使用原 OpenAI-compatible tool-calling API。MiniCPM 服务增加了 visual-only `/v1/chat/completions`，原 `/observe` 仍用于 AVID。新接口接收已采样的 image data URL 和原工具的交错时间标签，不伪造 PTS，不限制这些画面必须来自连续 16 秒窗口。实际 processor input 仍受 8192 token 限制，超限明确报错；它不会自动拆分或截断一个 Stitched Observation。

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8010/v1
export OPENAI_API_KEY=EMPTY
export TOOL_OPENAI_BASE_URL=http://127.0.0.1:8011/v1
export TOOL_OPENAI_API_KEY=EMPTY
export MLLM_BACKEND=MiniCPM-o-4_5

PYTHONPATH=. python eval/infer_bench_summ_vcs.py \
  --bench_name /path/to/new_run/egoschema_val500.jsonl \
  --tool_config tool_configs/vcs_paper_local.yaml \
  --model_name_or_path Qwen3.8-27B \
  --max_turns 20 --batch_size 1 --workers 1 \
  --data_start 0 --data_end 5 \
  --limit_scan_calls False --insert_frames False \
  --subject_registry True --use_subtitle False
```

先用 1 个 Observer、sample concurrency=1 验收，计时后再增加并发。设置 `workers` / `batch_size` 不会自动把请求分配到 8011–8014 四个 replica；若需要四副本吞吐，须用显式负载均衡或互不重叠的数据 shard。上面的命令不会启动模型服务。

`vcs_paper_local.yaml` 是本地模型适配设置：Scan 每 slice 最多 30 帧、Segment 最多 32 帧、Stitch 最多 32 帧。现有 `vcs_egoschema_paper_approx.yaml` 的 Stitch 上限为 128。论文正文给 Scan 每次 180 帧，Appendix B.1 又写每 slice 30 帧；必须记录分片策略及实际总量，不能称任意默认配置为严格复现。原 QA 路径没有 AVID 的累计 64 帧 / 64 音频秒共享账本。

### LongVideoBench

准备时必须给 `--subtitle-root`，指向标注 `subtitle_path` 的基目录。推理必须 `--use_subtitle True`。规范化 ASR 会交给 Planner，也可供原工具按区间检索；缺少可用 ASR 时拒绝冒充论文设置。注意完整 transcript 可能超过本地 Planner 的 context，需要实际验收，不能静默截断后仍作为同一协议。

### Video-MMMU

题目图片必须保留；可使用 Parquet 中的 image bytes 或 `--image-root` 下的本地图片。缺失 placeholder 所引用图片时失败。图片按 image 1、image 2 顺序输入，不能用视频尾帧偷偷替代缺失题图。

现有 Qwen 服务默认 `--language-model-only`，不能接收题图。该部署脚本已增加可选设置：重启时设 `QWEN38_TEXT_ONLY=0`，必要时设置 `QWEN38_MAX_IMAGES`（默认 4）。需重新测 GPU 显存和 Planner 的视觉输入；其余数据集可保留 text-only 模式。

## 记录、评分和验收范围

- QA 结果仍按原入口写入 `results/run_lods/`，包括 conversation、tool-call log、summary、tool-use CSV；conversation 另外记录 sample ID、dataset 和端到端 latency。
- Multiple-choice 使用原本的保守答案提取与 exact-match score，支持 A–J；没有把它宣称为六个官方 evaluator 的逐字节复现。正式报告另核对官方 parser、聚合方式与失败分母。
- 原入口有 retry，且 Subject Registry 增加 Planner 调用；这些都要进入新实验配置和成本分析，不能沿用 AVID 的“无自动 retry”假设。
- 本次入口验收包括真实 EgoSchema 媒体预检、六类 adapter fixture、真实 MMVU / LVBench 标注 schema 检查、mock QA loop 和 mock MiniCPM HTTP route。**尚未进行本轮 QA 的真实 GPU inference，未产生这些数据集的新 Accuracy。**

优先级与耗时分析见 [对比文档](../../MultiTest/LensWalk_原论文数据集适配与测试优先级.md)。
