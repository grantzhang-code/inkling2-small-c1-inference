# Inkling-2-Small 并发 1 最佳推理配置（单节点 8×B300）

**结论**：官方 SGLang 运行时 + TP8/EP8 + DSpark 投机解码 + MegaMoE + 块验证，并发 1 为 **488 tok/s**（端到端，含预填充；纯解码 499 tok/s，每步 7.19 ms，接受长度 3.59）。11-27 的基线（2×TP4 + DSpark + MegaMoE）是 389 tok/s，提升 25%。答案合法率、正常结束率都是 100%。

- **适用场景**：单条请求、交互、并发 ≤ 4。其他场景见下文「其他并发怎么选」一节。
- **测试机器**：gavinruan 的两台 Coyote B300 整机（qwjxn、4jjbc），测试时间 2026-11-30 22Z 到 12-01 00:15Z。这两台已于 12-01 被集群节点滚动更新驱逐。
- **1–12 张参考图的耗时**：只有**推算值**，没有按图数逐组实测过，见下文「1–12 张参考图的并发 1 耗时」一节。

## 运行环境

| 项 | 值 |
|---|---|
| 硬件 | 1 个节点，8 × NVIDIA B300 SXM6（NVLink），Coyote 集群 |
| 运行时 | 官方镜像 `lmsysorg/sglang:dev-inkling-2-small`，linux/amd64 digest `sha256:121d70faa8b6c454f0b565205ca10ec1e3c12fa8e76c2f4395a13dadf21bbb11`（nightly-dev-20261115-7b5fb39b，CUDA 13.0.3，FlashInfer 0.7.4）；MegaMoE 用镜像自带的 deep_gemm |
| 模型 | HF [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small)（MoE，总参数 594B，每个 token 激活约 17B），367 GB |
| 精度 | 不变：专家 NVFP4 + MXFP8，KV cache BF16，attention 为 fa4（Inkling2 强制），page 128，上下文 65,536 |
| 并行 | 单副本 TP8 / EP8，8 张卡一起处理每一个请求 |
| 投机解码 | DSpark：草稿头是 checkpoint 自带的 `mtp.safetensors`，每步起草 7 个 token，与原 token 一起验证 8 个 |
| 请求 | auto1500 四支路改写调用：v18b 支路提示词 + 用户指令 + 1–12 张参考图（base64 内联），答案 JSON schema 约束解码，`reasoning_effort: high`，`max_tokens: 32000`，温度 1（服务端默认） |

服务端完整参数（`serve/serve_c1_best.sh`）：

```bash
python -m sglang.launch_server --model-path $MODEL --host 0.0.0.0 --port 30000 \
  --tp-size 8 --ep-size 8 --attention-backend fa4 --bf16-gemm-backend torch --page-size 128 \
  --mem-fraction-static 0.8 --context-length 65536 --enable-multimodal \
  --served-model-name inkling2-small --trust-remote-code \
  --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --speculative-use-block-verification \
  --max-running-requests 64 --cuda-graph-max-bs-decode 64
```

- **相对默认配置只多三项**：`--speculative-algorithm DSPARK`、`--speculative-use-block-verification`、`--moe-a2a-backend megamoe`。
- **块验证**：对 DSpark 的采样草稿做块验证，输出分布与原模型一致（无损），每步多接受约 3% 的 token。
- **`--max-running-requests 64`**：实测时用的就是 64，它同时决定解码 CUDA Graph 的最大 batch。这个值不影响 batch 1 的速度，调大只会让启动变慢。

## 快速开始

### 1. 权重

```bash
export MODEL=/mnt/ephemeral/inkling2-lora/models/Inkling2
bash env/prepare_model.sh download
```

```bash
bash env/prepare_model.sh serve
```

- `download` 下载 367 GB 权重。
- `serve` 把 `config.json` 换成去掉 `quantization_config` 的版本，原文件保存为 `config.json.orig`。
- 本仓库所有 Inkling SGLang 服务都用这个版本；`config.json` 里还有 `quantization_config` 时，启动脚本会直接退出。

### 2. 运行时（两种方式选一）

**A. 能直接用镜像起容器**：在 `lmsysorg/sglang:dev-inkling-2-small@sha256:121d70fa…` 里运行 `serve/serve_c1_best.sh` 即可，不用安装。下面的 docker 命令是模板，**没有实际跑过**（实测都是方式 B）：

```bash
docker run --gpus all --ipc=host --shm-size 32g -p 30000:30000 -v /mnt/ephemeral:/mnt/ephemeral -v $PWD:/work \
  lmsysorg/sglang:dev-inkling-2-small@sha256:121d70faa8b6c454f0b565205ca10ec1e3c12fa8e76c2f4395a13dadf21bbb11 \
  bash -c 'cd /work && MODEL=/mnt/ephemeral/inkling2-lora/models/Inkling2 bash serve/serve_c1_best.sh'
```

**B. 不能换镜像的 pod**（例如 Coyote / Kueue 的 hold pod，实测用的是这种方式）：

```bash
python3 env/install_official_runtime.py --root /mnt/ephemeral/sglang-official
```

```bash
bash env/switch_runtime.sh official
```

- **安装**：`install_official_runtime.py` 从 Docker Hub 拉固定 digest 的 78 层（15.7 GB），逐层校验 sha256，按 OCI whiteout 规则解到 `rootfs/`（34 GB），并写出 `official.env`。11-30 在两台节点上实测，下载加解包各约 3.5 分钟。
- **切换**：镜像里的 venv 用的是绝对路径，所以 `switch_runtime.sh official` 要把 `/opt/sglang`、`/opt/python`、`/sgl-workspace` 指到解包出来的 rootfs。原来的指向保存在 `links.prev` 里，`restore` 可以还原。

### 3. 起服务

```bash
MODEL=$MODEL bash serve/serve_c1_best.sh
```

- 服务在前台运行，OpenAI 兼容接口在 `:30000`。可以用环境变量覆盖 `PORT`、`GPUS`、`MAX_RUNNING`、`EXTRA` 等。
- 用方式 B 时，脚本会自动 source `$OFFICIAL_ROOT/official.env`，并检查 `/opt/sglang` 是否已切到官方 rootfs。
- 启动大约需要几分钟。新节点第一次启动时 FA4 要 JIT 编译，约十几分钟，之后有缓存。
- `health` 返回 200 后就可以发请求。

### 4. 调用

请求就是标准的 OpenAI chat completions。参考图用 base64 data URL，`reasoning_effort` 设为 `high`，答案 schema 放在 `response_format` 里做约束解码：

```bash
python client/inkling_request.py --url http://127.0.0.1:30000 --body <某个 .body.json>
```

- `client/inkling_request.py` 提供三个函数：
  - `gemini_body_to_chat()`：把抓包下来的 Gemini 格式请求转成 chat 请求，与实测时逐字节一致；
  - `build_chat()`：用 system prompt、文字、图片路径、schema 直接拼请求；
  - `stream_chat()`：流式调用，返回答案、推理文本、服务端 token 数，以及首 token / 首个答案 token / 结束三个时间点。
- 回答里 `reasoning_content` 是思考过程，`content` 是答案 JSON。

### 5. 压测与收尾

```bash
python bench/c1_bench.py --url http://127.0.0.1:30000 --bodies <含 order.txt 的目录> --n 24 --out out/c1 --server-log serve.log
```

```bash
bash serve/serve_c1_best.sh stop
```

```bash
bash env/switch_runtime.sh restore
```

```bash
MODEL=$MODEL bash env/prepare_model.sh restore
```

- **压测**：`c1_bench.py` 先发 1 条预热请求（不计入），再按 `order.txt` 的前 N 条逐条串行发。
  - `tok_s`：完成 token 总数 ÷ 请求墙钟总时间，这就是表里的并发 1 数字。
  - `decode_tok_s`：首 token 之后的纯解码速度。
  - `accept_len`：从服务端日志读出的平均接受长度。
- **收尾**：`stop` 停服务，`restore` 把运行时软链和 `config.json` 都换回原样。
- **离线自测**（不需要 GPU）：`python tests/selftest_offline.py --bodies <目录>`。用假的流式服务端检查客户端和压测脚本的解析，并核对请求转换。

## 实测结果（并发 1，24 条真实请求串行）

- **请求**：auto1500 e2e 的 1,498 个四支路改写请求按 seed 42 打乱后取前 24 个，其中 21 个单图、3 个多图。
- **token 口径**：token 数取服务端的 completion_tokens。
- **每步耗时** = 接受长度 ÷ 解码 tok/s。温度 1 下接受长度每次在 3.4–3.7 之间随机浮动，tok/s 因此有约 ±3% 的噪声，比较配置时看每步耗时更准。
- **原始结果行**：在 `results/raw/c1_result_lines_20261130_1201.txt`，配置文件在 `results/raw/round3*.cfg`。

| 运行时 | 配置（都开 DSpark） | 并发 1 tok/s | 纯解码 tok/s | 接受长度 | 每步耗时 |
|---|---|---|---|---|---|
| 官方 | TP8 + MegaMoE | 481.4 | 491.9 | 3.49 | 7.10 ms |
| **官方** | **TP8 + MegaMoE + 块验证（本仓库配置）** | **488.2** | **499.0** | 3.59 | 7.19 ms |
| 官方 | TP8 + MegaMoE + 块验证 + 验证 split-KV（两台各测一次） | 485.0 / 482.8 | 496.8 / 493.9 | 3.60 / 3.59 | 7.25 / 7.26 ms |
| Miles | TP4 + MegaMoE（11-27 最优，基线） | 388.9 | 395.3 | 3.52 | 8.89 ms |
| Miles | TP8 + MegaMoE | 434.1 | 443.0 | 3.50 | 7.91 ms |
| Miles | TP8 + MegaMoE + 块验证 | 455.6 | 463.5 | 3.66 | 7.89 ms |
| Miles | TP8 + MegaMoE + 块验证 + 验证 split-KV | 460.5 | 469.8 | 3.58 | 7.62 ms |

- **Miles 运行时**：指 `radixark/miles:inkling-2-small` 里的 dev 版 SGLang，MegaMoE 用的是旁路编译的补丁版 sgl-deep-gemm。
- **官方运行时快在哪**：每步约 7.1–7.3 ms，比 Miles 的最好成绩 7.62 ms 快。
- **split-KV 开关**（`SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1`）：在 Miles 上能把每步从 7.89 ms 降到 7.62 ms，在官方运行时上没有收益，反而慢约 0.07 ms，所以本配置不开。
- **本配置这 24 条的单条耗时**：中位 9.6 s，首 token 中位 0.23 s，输出 token 中位 4,566。

**试过但无效，或起不来**：FlashInfer allreduce 融合（确认已生效，无收益）、torch 对称内存 allreduce、multimem allreduce、EP1（MoE 纯 TP 切分）、少于 64 token 时也走 MegaMoE（`MEGA_MOE_MIN_TOKENS=8`，更慢）、single-batch overlap（与 MegaMoE 不兼容）、trtllm_mha decode attention（Inkling2 强制 FA4）。

**profile 结论**（Miles 运行时，TP0 的 40 个解码步）：
- GPU 一直忙满，每步 kernel 时间与实测每步耗时一致，瓶颈不在 CPU 调度。
- 验证前向是一个含 1,283 个 kernel 的 CUDA Graph，每层约 27 个，大多只有 3–6 µs。小 batch 下耗时由 kernel 数量决定，再往下要靠 kernel 融合。

## 1–12 张参考图的并发 1 耗时（推算值）

**这张表是推算，不是逐组实测**。多图请求没有按图数抽题在本配置下逐条跑过。推算公式：

> 耗时 = 首 token 时间 + 输出 token ÷ 499 tok/s

- **499 tok/s**：本配置在上面 24 条请求上实测的纯解码速度。
- **首 token 时间** = 0.15 + 0.07 × 图数（秒），由 11-30 的并发 1 实测拟合（Miles 运行时，单图约 0.2 s，9 张图约 0.8 s）。官方运行时上只实测了单图，首 token 中位 0.23 s，多图没测。
- **输出 token**：取自 12-01 在 auto1500-v5 上的零样本作答（1,540 题，v18b，reasoning high），文件是 `results/a1500v5_token_lengths_20261201.jsonl`。输出长度由模型和请求决定，与服务配置无关。
- **复算**：`python bench/estimate_by_images.py`。按中位输出那一列就是 12-01 汇报过的数字（约 9 / 13 / 16 / 19 / … s）。

| 参考图张数 | 题数 | 输出 token 中位 | 其中思考 token 中位 | 首 token 估计（s） | **并发 1 耗时估算（s，按中位输出）** | 逐题估算的均值（s） |
|---|---|---|---|---|---|---|
| 1 | 1,271 | 4,516 | 3,148 | 0.22 | **9.3** | 10.3 |
| 2 | 134 | 6,170 | 4,274 | 0.29 | **12.7** | 13.4 |
| 3 | 43 | 7,681 | 5,544 | 0.36 | **15.8** | 16.5 |
| 4 | 29 | 9,324 | 6,529 | 0.43 | **19.1** | 18.4 |
| 5 | 13 | 8,226 | 5,276 | 0.50 | **17.0** | 18.6 |
| 6 | 13 | 8,903 | 6,427 | 0.57 | **18.4** | 22.0 |
| 7 | 9 | 6,799 | 4,631 | 0.64 | **14.3** | 18.1 |
| 8 | 8 | 9,220 | 6,554 | 0.71 | **19.2** | 18.9 |
| 9 | 7 | 8,141 | 5,495 | 0.78 | **17.1** | 17.2 |
| 10 | 3 | 6,240 | 3,627 | 0.85 | **13.4** | 14.4 |
| 11 | 7 | 11,482 | 8,840 | 0.92 | **23.9** | 23.3 |
| 12 | 3 | 10,569 | 7,210 | 0.99 | **22.2** | 24.1 |
| 5–12 合并 | 63 | 8,481 | 5,911 | 0.71 | **17.7** | 19.7 |
| 全部 | 1,540 | 4,999 | 3,474 | 0.22 | **10.2** | 11.3 |

- **耗时几乎全由输出长度决定**。图越多，思考和答案越长：单图输出约 4,500 token，4 张以上约 8,000–11,000 token。预填充（含图像编码）即使 12 张图也不到 1 秒。
- **单图有实测佐证**：上面 24 条请求以单图为主，实测单条耗时中位 9.6 s，与单图估算的 9.3 s 一致。
- **5 张及以上每组只有 3–13 题**，单组数字噪声大。例如 7 张、10 张那两组偏低，看"5–12 合并"那行更可靠：约 18–20 s，其中中位 17.7 s、均值 19.7 s。
- **温度 1 下同一题每次的输出长度都不同**，单条请求的实际耗时会在估算值上下浮动。
- 11-30 用 Miles 运行时 460 tok/s 的配置做过同样的推算（思考 447 tok/s、答案 538 tok/s，按均值算），结果是单图约 11.0 s、5–12 张约 20.9 s。

## 其他并发怎么选

下表数字来自 Miles 运行时，官方运行时只测了并发 1。闭环压测，每档 150 s，单位 tok/s：

| 并发 | TP8 单副本（块验证 + split-KV） | 2×TP4 双副本（同上） |
|---|---|---|
| 1 | **463** | 415 |
| 4 | 1,423 | 1,437 |
| 16 | 3,892 | 3,756 |
| 32 | 5,053 | **6,219** |

- **并发 ≤ 4**：用本仓库配置（TP8 单副本）。
- **并发 32 及以上**：用 2×TP4 双副本，每副本 TP4 + DSpark + MegaMoE + 块验证。Inkling2 不支持 `--dp-size`，两个副本要起成两个独立进程。
- **一次性大批量（≥ 500 并发，比如一次跑完整个测试集）**：用 2×TP4、不开投机、MegaMoE，每副本 `--max-running-requests 512 --cuda-graph-max-bs-decode 512`，客户端直连两个副本，不经 router。
  - 11-27 实测 1,498 题 531 s，满载约 2.2–2.6 万 tok/s/节点。
  - 这种场景下开 DSpark 反而慢 16–20%：每副本超过约 32 并发后，每步验证 8 个 token 会让 GPU 算力饱和。

## 精度

- **块验证**：输出分布与原模型一致。
- **TP4→TP8、换运行时**：权重和精度都不变，只改变归约顺序。
- **DSpark**：温度大于 0 时走标准拒绝采样，输出分布与原模型一致。11-27 用温度 1 下的输出长度分布做过检验，KS p 0.15–1.0，合法率没有下降。
- **还没做的**：本配置（官方运行时）没有做过端到端出图 + GSB 对照。

## 文件

| 路径 | 内容 |
|---|---|
| `env/install_official_runtime.py` | 把官方镜像（固定 digest）解包到 pod 的本地盘 |
| `env/switch_runtime.sh` | 切换 `/opt/sglang` 等软链：`official`、`restore`、`show` |
| `env/prepare_model.sh` | 下载权重、切换 serving 用的 `config.json`：`download`、`serve`、`restore` |
| `serve/serve_c1_best.sh` | 本配置的启动脚本；`stop` 停服务 |
| `client/inkling_request.py` | 构造请求、流式调用、计时 |
| `bench/c1_bench.py` | 并发 1 tok/s 压测（固定请求串行） |
| `bench/estimate_by_images.py` | 1–12 张参考图耗时推算 |
| `tests/selftest_offline.py` | 离线自测 |
| `results/raw/` | 11-30 / 12-01 全部并发 1 原始结果行和官方运行时的配置文件 |
| `results/a1500v5_token_lengths_20261201.jsonl` | 1,540 题的图数和 token 数（不含内容） |

- **请求体不在仓库里**：里面有用户参考图。auto1500-v5 的 1,540 个请求在 `s3://core-cn-oss.canva.com/usr/grantzhang/inkling2-lora/inkling2-small-lora-knn73k-1130-eval/a1500v5-v18b-bodies/{A,B}/`，每个文件是 `{key, body}`，body 为 Gemini 格式。
- **官方运行时逐条明细已丢失**：qwjxn、4jjbc 被驱逐时，官方运行时的逐条请求明细、profile 和多并发结果都随 pod 本地盘丢了，留下的只有监视器当时记下的汇总行。
