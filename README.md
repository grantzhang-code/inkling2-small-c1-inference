# Inkling-2-Small 并发 1 最佳推理配置（单节点 8×B300）

## 交付说明

| 项 | 内容 |
|---|---|
| 版本 | tag **`v1.0`**（`git clone --branch v1.0 https://github.com/grantzhang-code/inkling2-small-c1-inference.git`） |
| 结论 | 官方 SGLang 运行时 + TP8/EP8 + DSpark 投机解码 + MegaMoE + 块验证：并发 1 **488 tok/s**（端到端含预填充；纯解码 499 tok/s）。11-27 基线 389 tok/s，提升 25%。答案合法率、正常结束率都是 100% |
| 单条耗时 | 实测 24 条（以单图为主）中位 9.6 s；1–12 张参考图的耗时为推算值，单图中位约 9.3 s、5–12 张约 18–20 s（见下文表格） |
| 适用场景 | 单条请求、交互、并发 ≤ 4。并发 ≥ 32 或一次性大批量要换配置，见「其他并发怎么选」 |
| 推理脚本 | `serve/serve_c1_best.sh`（服务端）、`client/inkling_request.py`（客户端）、`run.sh`（一键入口） |
| 运行环境配置 | `config/c1_best.env`：镜像和 digest、模型路径、端口、GPU、并行与精度参数、共享节点钩子 |
| 实测数据 | `results/raw/`（原始结果行）、`results/a1500v5_token_lengths_20261201.jsonl`（1,540 题的 token 数） |
| 测试机器 | gavinruan 的两台 Coyote B300 整机（qwjxn、4jjbc），2026-11-30 22Z 到 12-01 00:15Z |

## 三步上手

**0. 取代码，按需改配置**：

```bash
git clone --branch v1.0 https://github.com/grantzhang-code/inkling2-small-c1-inference.git
cd inkling2-small-c1-inference
```

- 一般只需要改 `config/c1_best.env` 里的 `MODEL`（权重目录）和 `PORT`。
- 也可以不改文件，直接在命令前用环境变量覆盖，例如 `MODEL=/data/Inkling2 bash run.sh serve`。

**1. 运行时和权重**：

```bash
bash run.sh install
```

```bash
bash run.sh model
```

- **`install`**：只有不能换镜像的 pod 才需要（例如 Coyote / Kueue 的 hold pod，实测就是这种）。
  - 它从 Docker Hub 拉固定 digest 的官方镜像（78 层、15.7 GB），逐层校验 sha256 后解包到 `$OFFICIAL_ROOT`（34 GB），再把 `/opt/sglang`、`/opt/python`、`/sgl-workspace` 指过去。
  - 11-30 实测下载加解包约 3.5 分钟。
  - 如果你能直接在 `lmsysorg/sglang:dev-inkling-2-small@sha256:121d70fa…` 镜像里运行，跳过这一步。
- **`model`**：权重不完整时从 HF 下载（367 GB），然后把 `config.json` 换成去掉 `quantization_config` 的版本，原文件保存为 `config.json.orig`。

**2. 起服务并冒烟**：

```bash
bash run.sh serve
```

```bash
bash run.sh smoke
```

- **`serve`**：后台启动，日志写到 `logs/serve.log`，等 `/health` 返回 200 后才退出。
  - 新节点第一次启动时 FA4 要 JIT 编译，约 10–15 分钟；之后几分钟就能起来。
  - 启动前会检查 `$GPUS` 上的显存是否已经空出来（每卡 < 500 MiB）。
- **`smoke`**：发一条合成请求，不需要任何内部数据：一张程序生成的图 + 一句编辑指令，reasoning high，答案用 JSON schema 约束。打印耗时和解码速度，最后一行是 `SMOKE_OK` 才算通过。`bash run.sh smoke 4` 可以带 4 张图。

**3. 用完收尾**：

```bash
bash run.sh stop
```

```bash
bash run.sh restore
```

- `stop` 停服务；`restore` 把 `/opt` 下的软链和 `config.json` 都换回原样。
- 一次跑完前三步：`bash run.sh all`，等于 install + model + serve + smoke。
- **共享 GPU 节点**：节点上有保活之类的占卡任务时，在配置里设 `PRE_SERVE_HOOK` / `POST_STOP_HOOK`，让它在起服务前让出 GPU、停服务后恢复。`config/c1_best.env` 里有 gavinruan hold 的示例。

## 运行环境配置

| 项 | 值 |
|---|---|
| 硬件 | 1 个节点，8 × NVIDIA B300 SXM6（NVLink） |
| 运行时 | 官方镜像 `lmsysorg/sglang:dev-inkling-2-small`，linux/amd64 digest `sha256:121d70faa8b6c454f0b565205ca10ec1e3c12fa8e76c2f4395a13dadf21bbb11`（nightly-dev-20261115-7b5fb39b，CUDA 13.0.3，FlashInfer 0.7.4）；MegaMoE 用镜像自带的 deep_gemm |
| 模型 | HF [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small)（MoE，总参数 594B，每个 token 激活约 17B），367 GB |
| 精度 | 原样：专家 NVFP4 + MXFP8，KV cache BF16，attention 为 fa4（Inkling2 强制），page 128，上下文 65,536 |
| 并行 | 单副本 TP8 / EP8，8 张卡一起处理每一个请求 |
| 投机解码 | DSpark：草稿头是 checkpoint 自带的 `mtp.safetensors`，每步起草 7 个 token，与原 token 一起验证 8 个；加块验证（无损，输出分布与原模型一致） |
| 客户端 | 只用 Python 3 标准库（遇到非 PNG / JPEG 图片时才需要 PIL） |

`config/c1_best.env` 里的变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SGLANG_IMAGE` / `SGLANG_IMAGE_DIGEST` | `lmsysorg/sglang:dev-inkling-2-small` / `sha256:121d70fa…` | 固定的官方镜像 |
| `OFFICIAL_ROOT` | `/mnt/ephemeral/sglang-official` | `run.sh install` 解包的位置；在镜像内运行时不用 |
| `HF_REPO` / `MODEL` | `thinkingmachines/Inkling-2-Small` / `/mnt/ephemeral/inkling2-lora/models/Inkling2` | 权重来源、本地目录 |
| `PORT` / `GPUS` / `SERVED_NAME` | `30000` / `0,…,7` / `inkling2-small` | 服务端口、用哪些卡、请求里的 `model` 名 |
| `MAX_RUNNING` | `64` | 最大并发请求数，也是解码 CUDA Graph 的最大 batch；不影响 batch 1 的速度（实测值 64） |
| `TP` / `EP` / `CONTEXT` / `MEMFRAC` | `8` / `8` / `65536` / `0.8` | 实测配置，改了就不再是 488 tok/s 的配置 |
| `EXTRA` | 空 | 额外的服务端参数 |
| `PRE_SERVE_HOOK` / `POST_STOP_HOOK` / `GPU_FREE_MIB` | 空 / 空 / `500` | 共享节点用的钩子和显存检查阈值 |

`run.sh serve` 最终执行的命令（`serve/serve_c1_best.sh`）：

```bash
python -m sglang.launch_server --model-path $MODEL --host 0.0.0.0 --port 30000 \
  --tp-size 8 --ep-size 8 --attention-backend fa4 --bf16-gemm-backend torch --page-size 128 \
  --mem-fraction-static 0.8 --context-length 65536 --enable-multimodal \
  --served-model-name inkling2-small --trust-remote-code \
  --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --speculative-use-block-verification \
  --max-running-requests 64 --cuda-graph-max-bs-decode 64
```

- 相对默认配置只多了三项：`--speculative-algorithm DSPARK`、`--speculative-use-block-verification`、`--moe-a2a-backend megamoe`。
- 用 `run.sh install` 装的运行时，脚本会先 source `$OFFICIAL_ROOT/official.env`，并检查 `/opt/sglang` 已经切到官方 rootfs。
- Coyote hold pod 里带的多机 EFA / OFI-NCCL 环境变量会先清掉，单机服务不需要它们。

## 调用方式

服务端是 OpenAI 兼容的 chat completions 接口（`POST /v1/chat/completions`）。实测用的请求格式：

```json
{
  "model": "inkling2-small",
  "messages": [
    {"role": "system", "content": "<四支路之一的 v18b 改写提示词>"},
    {"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
      {"type": "text", "text": "<用户的编辑指令>"}
    ]}
  ],
  "reasoning_effort": "high",
  "max_tokens": 32000,
  "response_format": {"type": "json_schema", "json_schema": {"name": "rewrite", "schema": {}, "strict": true}}
}
```

- 参考图用 base64 data URL，可以有多张，按顺序放在 user content 里。
- 温度用服务端默认值 1。
- 回答里 `reasoning_content` 是思考过程，`content` 是符合 schema 的答案 JSON。

Python 客户端（`client/inkling_request.py`）：

```python
import sys; sys.path.insert(0, "client")
from pathlib import Path
from inkling_request import build_chat, stream_chat

req = build_chat(system_prompt, [Path("ref1.png"), Path("ref2.jpg"), "用户指令"], schema=answer_schema, effort="high")
r = stream_chat("http://127.0.0.1:30000", req)
print(r["answer"], r["completion_tokens"], r["reasoning_tokens"], r["end"] - r["start"])
```

- `build_chat()`：用 system prompt、文字、图片路径、schema 拼请求。
- `stream_chat()`：流式调用，返回答案、思考文本、服务端 token 数，以及发出、首 token、首个答案 token、结束四个时间点。
- `gemini_body_to_chat()`：把抓包下来的 Gemini 格式请求（`{key, body}` 文件）转成上面的 chat 请求，与实测时逐字节一致。
- 单条命令行调用：`python3 client/inkling_request.py --url http://127.0.0.1:30000 --body <某个 .body.json>`。

## 实测结果（并发 1，24 条真实请求串行）

- **请求**：auto1500 e2e 的 1,498 个四支路改写请求，按 seed 42 打乱后取前 24 个（21 单图 + 3 多图），逐条串行发送。
- **token 口径**：服务端的 completion_tokens。
- **每步耗时** = 接受长度 ÷ 解码 tok/s。温度 1 下接受长度每次在 3.4–3.7 之间随机浮动，tok/s 因此有约 ±3% 的噪声；比较配置时看每步耗时更准。
- **复现**：`bash run.sh bench <含 order.txt 的请求目录>`（脚本 `bench/c1_bench.py`）。原始结果行在 `results/raw/`。

| 运行时 | 配置（都开 DSpark） | 并发 1 tok/s | 纯解码 tok/s | 接受长度 | 每步耗时 |
|---|---|---|---|---|---|
| 官方 | TP8 + MegaMoE | 481.4 | 491.9 | 3.49 | 7.10 ms |
| **官方** | **TP8 + MegaMoE + 块验证（本交付配置）** | **488.2** | **499.0** | 3.59 | 7.19 ms |
| 官方 | TP8 + MegaMoE + 块验证 + 验证 split-KV（两台各测一次） | 485.0 / 482.8 | 496.8 / 493.9 | 3.60 / 3.59 | 7.25 / 7.26 ms |
| Miles | TP4 + MegaMoE（11-27 最优，基线） | 388.9 | 395.3 | 3.52 | 8.89 ms |
| Miles | TP8 + MegaMoE | 434.1 | 443.0 | 3.50 | 7.91 ms |
| Miles | TP8 + MegaMoE + 块验证 | 455.6 | 463.5 | 3.66 | 7.89 ms |
| Miles | TP8 + MegaMoE + 块验证 + 验证 split-KV | 460.5 | 469.8 | 3.58 | 7.62 ms |

- **Miles 运行时**：`radixark/miles:inkling-2-small` 里的 dev 版 SGLang，MegaMoE 用的是旁路编译的补丁版 sgl-deep-gemm。
- **split-KV 开关**（`SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1`）：在 Miles 上有用（7.89 → 7.62 ms）；在官方运行时上没有收益，反而慢约 0.07 ms，所以本配置不开。
- **本配置这 24 条的单条耗时**：中位 9.6 s，首 token 中位 0.23 s，输出 token 中位 4,566。
- **试过但无效，或起不来**：
  - FlashInfer allreduce 融合（确认已生效，无收益）、torch 对称内存 allreduce、multimem allreduce；
  - EP1（MoE 纯 TP 切分）、少于 64 token 时也走 MegaMoE（更慢）；
  - single-batch overlap（与 MegaMoE 不兼容）、trtllm_mha decode attention（Inkling2 强制 FA4）。
- **profile 结论**（Miles 运行时）：GPU 一直忙满。验证前向是一个含 1,283 个小 kernel 的 CUDA Graph，每层约 27 个，大多只有 3–6 µs；小 batch 下耗时由 kernel 数量决定，再往下要靠 kernel 融合。

## 1–12 张参考图的并发 1 耗时（推算值）

**这张表是推算，不是逐组实测。** 多图请求没有按图数抽题、在本配置下逐条跑过。推算公式：

> 单题耗时 = 首 token 时间 + 输出 token ÷ 499 tok/s

- **499 tok/s**：本配置在上面 24 条请求上实测的纯解码速度。
- **首 token 时间** = 0.15 + 0.07 × 图数（秒）：由 11-30 的并发 1 实测拟合（Miles 运行时，单图约 0.2 s，9 张图约 0.8 s）。官方运行时只实测了单图，首 token 中位 0.23 s。
- **输出 token**：每道题的实际输出长度，来自 12-01 在 auto1500-v5 上的零样本作答（1,540 题，v18b，reasoning high），文件是 `results/a1500v5_token_lengths_20261201.jsonl`。输出长度由模型和请求决定，与服务配置无关。
- **中位和均值**：先按公式算出每道题的耗时，再按组取中位和均值。同组内首 token 时间相同，所以中位耗时就等于按中位输出 token 算出的耗时。
- **复算**：`python3 bench/estimate_by_images.py`。

| 参考图张数 | 题数 | 输出 token 中位 | 其中思考 token 中位 | 首 token 估计（s，组内平均） | **耗时中位（s）** | **耗时均值（s）** |
|---|---|---|---|---|---|---|
| 1 | 1,271 | 4,516 | 3,148 | 0.22 | **9.3** | **10.3** |
| 2 | 134 | 6,170 | 4,274 | 0.29 | **12.7** | **13.4** |
| 3 | 43 | 7,681 | 5,544 | 0.36 | **15.8** | **16.5** |
| 4 | 29 | 9,324 | 6,529 | 0.43 | **19.1** | **18.4** |
| 5 | 13 | 8,226 | 5,276 | 0.50 | **17.0** | **18.6** |
| 6 | 13 | 8,903 | 6,427 | 0.57 | **18.4** | **22.0** |
| 7 | 9 | 6,799 | 4,631 | 0.64 | **14.3** | **18.1** |
| 8 | 8 | 9,220 | 6,554 | 0.71 | **19.2** | **18.9** |
| 9 | 7 | 8,141 | 5,495 | 0.78 | **17.1** | **17.2** |
| 10 | 3 | 6,240 | 3,627 | 0.85 | **13.4** | **14.4** |
| 11 | 7 | 11,482 | 8,840 | 0.92 | **23.9** | **23.3** |
| 12 | 3 | 10,569 | 7,210 | 0.99 | **22.2** | **24.1** |
| 5–12 合并 | 63 | 8,481 | 5,911 | 0.68 | **17.6** | **19.7** |
| 全部 | 1,540 | 4,999 | 3,474 | 0.25 | **10.3** | **11.3** |

- **怎么用**：估「一般一条请求要等多久」看中位；估「一批题总共要跑多久」看均值。例如全部 1,540 题串行，约 1,540 × 11.3 s ≈ 4.8 小时。
- **均值大多高于中位**：少数题思考特别长，把平均值拉高了。
- **耗时几乎全由输出长度决定**：图越多，思考和答案越长。单图输出约 4,500 token，4 张以上约 8,000–11,000 token；预填充（含图像编码）即使 12 张图也不到 1 秒。
- **单图有实测佐证**：上面 24 条请求以单图为主，实测单条耗时中位 9.6 s，与单图推算的 9.3 s 一致。
- **小组看合并行**：5 张及以上每组只有 3–13 题，单组数字噪声大（如 7 张中位 14.3、均值 18.1），看「5–12 合并」那行更可靠。
- **单条实际耗时会浮动**：温度 1 下同一题每次的输出长度都不同。

## 其他并发怎么选

下表数字来自 Miles 运行时，官方运行时只测了并发 1。闭环压测，每档 150 s，单位 tok/s：

| 并发 | TP8 单副本（块验证 + split-KV） | 2×TP4 双副本（同上） |
|---|---|---|
| 1 | **463** | 415 |
| 4 | 1,423 | 1,437 |
| 16 | 3,892 | 3,756 |
| 32 | 5,053 | **6,219** |

- **并发 ≤ 4**：用本交付配置（TP8 单副本）。
- **并发 32 及以上**：用 2×TP4 双副本，每副本 TP4 + DSpark + MegaMoE + 块验证。Inkling2 不支持 `--dp-size`，两个副本要起成两个独立进程。本仓库没有打包这个配置。
- **一次性大批量（≥ 500 并发）**：用 2×TP4、不开投机、MegaMoE，每副本 `--max-running-requests 512 --cuda-graph-max-bs-decode 512`，客户端直连两个副本、不经 router。本仓库也没有打包这个配置。
  - 11-27 实测 1,498 题 531 s，满载约 2.2–2.6 万 tok/s/节点。
  - 这种场景开 DSpark 反而慢 16–20%：每副本超过约 32 并发后，每步验证 8 个 token 会让 GPU 算力饱和。

## 精度

- **块验证**：输出分布与原模型一致。
- **TP4→TP8、换运行时**：权重和精度都不变，只改变归约顺序。
- **DSpark**：温度大于 0 时走标准拒绝采样，输出分布与原模型一致。11-27 用温度 1 下的输出长度分布检验过，KS p 0.15–1.0，合法率没有下降。
- **还没做**：本配置没有做过端到端出图 + GSB 对照。

## 已知限制

- **v1.0 的脚本只做过离线验证**：用假的 GPU 和服务端跑通了 `run.sh` 的 model → serve → smoke → stop → restore，服务端启动参数与实测配置逐项一致，请求转换与实测时逐字节一致（`tests/selftest_offline.py`）。整理后的这套脚本还没在 B300 上实际起过服务；488 tok/s 是用同样参数的原始脚本测出来的。
- **docker 方式没测过**：直接在官方镜像里运行这条路径没测过，实测都是 `run.sh install` 的方式。
- **1–12 张参考图的耗时是推算**：多图的首 token 时间也没在官方运行时上测过。
- **官方运行时的逐条明细已丢失**：测试节点 qwjxn、4jjbc 于 12-01 被集群节点滚动更新驱逐，逐条请求明细、profile 和多并发结果随 pod 本地盘丢失，只留下汇总行（`results/raw/`）。
- **请求体不在仓库里**：里面有用户参考图。auto1500-v5 的 1,540 个请求在 `s3://core-cn-oss.canva.com/usr/grantzhang/inkling2-lora/inkling2-small-lora-knn73k-1130-eval/a1500v5-v18b-bodies/{A,B}/`，需要内部权限。

## 文件

| 路径 | 内容 |
|---|---|
| `run.sh` | 一键入口：`install`、`model`、`serve`、`smoke`、`bench`、`status`、`stop`、`restore`、`all` |
| `config/c1_best.env` | 运行环境配置（所有脚本都读它，环境变量优先） |
| `serve/serve_c1_best.sh` | 服务端启动脚本（前台运行；`stop` 停服务） |
| `env/install_official_runtime.py` | 把官方镜像按固定 digest 解包到 pod 的本地盘 |
| `env/switch_runtime.sh` | 切换 `/opt/sglang` 等软链：`official`、`restore`、`show` |
| `env/prepare_model.sh` | 下载权重、切换 `config.json`：`download`、`serve`、`restore` |
| `client/inkling_request.py` | 构造请求、流式调用、计时 |
| `client/smoke_request.py` | 合成请求冒烟测试 |
| `bench/c1_bench.py` | 并发 1 tok/s 压测（固定请求串行） |
| `bench/estimate_by_images.py` | 1–12 张参考图耗时推算（中位、均值） |
| `tests/selftest_offline.py` | 离线自测（不需要 GPU） |
| `results/raw/` | 11-30 / 12-01 全部并发 1 原始结果行，以及官方运行时的配置文件 |
| `results/a1500v5_token_lengths_20261201.jsonl` | 1,540 题的图数和 token 数（不含内容） |
