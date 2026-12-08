# Qwen 专用化精简方案与操作手册

> 目标：本仓库（vLLM fork）只用于适配 **Qwen 系列模型**，通过逐轮精简降低维护与构建成本。
>
> **已定决策**：支持范围为 Qwen 文本 + VL；仅保留 NVIDIA CUDA 平台；验证模型为 **Qwen3.8-27B**。
>
> **核心结论**：vLLM 的模型、reasoning parser、tool parser 都是**注册制 + 懒加载**，删除未被注册引用的文件是安全的；真正的风险点在**注册表同步**（`registry.py`、各 `__init__.py` 注册项）和 **C++ 绑定层**（`csrc/torch_bindings.cpp`、`ops.h`、`CMakeLists.txt`）。
>
> **分工**：本机（Windows）只做删代码 + 引用检查 + 暂存，commit 由用户完成；GPU 机器负责 docker build 和模型验证。每轮一笔提交 + 一个递增镜像 tag（`vllm-slim:rN`），失败只回退当轮。
>
> 体积参考（精简前）：`vllm/` 70M、`tests/` 44M、`docs/` 36M、`rust/` 9.9M、`csrc/` 7.8M。

---

## 1. 必须保留（Qwen 适配链路）

### 1.1 Qwen 模型实现

| 位置                                                     | 内容                                                                                                                                                                                                                          |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `vllm/model_executor/models/qwen*.py`、`colqwen*.py` | 上游 Qwen 全系：qwen2/3 文本、qwen2_vl、qwen2_5_vl、qwen3_vl(_moe)、qwen2_audio、qwen2_5_omni、qwen3_omni、qwen3_next(_mtp)、qwen3_asr 系列、qwen3_eagle3/dflash/dspark/dspine/xpress（投机解码）、qwen2_rm 等，共 ~27 个文件 |
| `vllm/models/qwen3_5/`                                 | 本 fork 定制的 Qwen3.5（`common/` + `amd/`、`nvidia/`、`xpu/` 平台实现；验证模型 Qwen3.8-27B 走 `nvidia/`）                                                                                                         |
| `vllm/models/qwen4_exp/`                               | 本 fork 定制的 Qwen4 实验版（`common/` + `amd/`、`nvidia/`）                                                                                                                                                            |
| `vllm/models/common/`                                  | 模型公共算子（`ops/`），多个定制模型共用，**保留**                                                                                                                                                                    |
| `vllm/model_executor/models/registry.py`               | 模型注册表：Qwen 相关映射保留，非 Qwen 映射删除（懒加载，删映射不影响其他模型）                                                                                                                                               |

### 1.2 Qwen 输出解析链路

| 位置                                                              | 内容                                                                          |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `vllm/reasoning/qwen3_engine_reasoning_parser.py`               | qwen3 reasoning 解析器（注册名 `qwen3`）                                    |
| `vllm/tool_parsers/qwen3_engine_tool_parser.py`                 | qwen3 工具调用解析（注册名 `qwen3_coder` / `qwen3_json` / `qwen3_xml`） |
| `vllm/tool_parsers/hermes_tool_parser.py`                       | Qwen2/2.5 系列通用 hermes 格式工具解析                                        |
| `vllm/parser/qwen3.py`                                          | 引擎侧 qwen3 解析                                                             |
| `vllm/reasoning/__init__.py`、`vllm/tool_parsers/__init__.py` | 注册表：只保留 Qwen 相关注册项                                                |

### 1.3 公共基础设施（与模型无关，全部保留）

`vllm/v1/`（引擎）、`vllm/engine/`、`vllm/config/`、`vllm/entrypoints/`、`vllm/distributed/`、`vllm/compilation/`、`vllm/model_executor/layers/`（linear/layernorm/fused_moe/rotary 等）、`vllm/model_executor/model_loader/`、`vllm/multimodal/`（Qwen-VL 需要）、`vllm/lora/`、`vllm/inputs/`、`vllm/outputs.py`、`vllm/platforms/cuda.py` 等。

### 1.4 Qwen 相关 C++ kernel

| 位置                                 | 内容                                                                                                    |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| `csrc/qwen4_exp/hc_up_gate_mix.cu` | Qwen4 实验版专用 kernel                                                                                 |
| 通用 kernel（保留）                  | `activation/layernorm/pos_encoding/cache/sampler/moe/attention/quantization` 等目录及根级通用 `.cu` |

---

## 2. 可精简候选（按风险从低到高）

### L0 — 纯资产，删除零风险（✅ 完成）

| 目标                           | 说明                                                                                    | 状态     |
| ------------------------------ | --------------------------------------------------------------------------------------- | -------- |
| `tests/`（44M）              | 全量删除                                                                                | ✅ r1a   |
| `docs/`（36M）               | 全量删除                                                                                | ✅ r1b   |
| `examples/`、`benchmarks/` | 全量删除                                                                                | ✅ r1c   |
| `recipes/models/` 非 Qwen    | 只保留 `Qwen/`                                                                        | ✅ r1d-1 |
| `docker/` 非 CUDA 文件       | Dockerfile.cpu/xpu/zen/s390x/ppc64le/rocm*、build_vllm_ppc64le.sh、docker-bake-rocm.hcl | ✅ r1d-2 |
| `.buildkite/test_areas/`     | 随 tests 删除而失效的测试分区配置；`.buildkite` 其余 CI 配置保留不动                  | ✅ r1d-3 |

### L1 — 注册制懒加载模块，删除安全（需同步注册表）（✅ 完成）

| 目标                                                                                                                                                                                | 说明                                                                                                                                                                                    | 状态            |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| `vllm/models/` 下非 Qwen 定制模型：kimi_k3、muse_spark、deepseek 系列、inkling/2、minimax_m3、glm5next、hy_v4(_flash)、step5、mistral、dots3_note、flint、nemotron_shortcut、beam | 17 个目录、1088 个文件、43 万行已删除；同步清理了 quantization/warmup 启动路径引用与 `registry.py` 映射；现仅剩 `common/`、`qwen3_5/`、`qwen4_exp/`                             | ✅ r2a-1～r2a-4 |
| `vllm/model_executor/models/` 非 Qwen 上游模型                                                                                                                                    | 254 个文件、16.9 万行已删除（按 import 闭包保留 43 个 .py + `transformers/`）；`registry.py` 映射同步删除；误删的 `expert_substitution.py` 已恢复                                 | ✅ r2b-1、r2b-2 |
| `vllm/reasoning/` 非 Qwen 解析器                                                                                                                                                  | 41 个文件、4214 行已删除；仅剩 `__init__.py`（注册表仅 qwen3）、`abs_reasoning_parsers.py`、`qwen3_engine_reasoning_parser.py`                                                    | ✅ r2c-1        |
| `vllm/tool_parsers/` 非 Qwen 解析器                                                                                                                                               | 57 个文件、12224 行已删除；注册表仅 hermes/qwen3_coder/qwen3_json/qwen3_xml；保留 `streaming.py`/`structural_tag_registry.py`/`tool_strict_level.py`/`utils.py` 基础设施        | ✅ r2c-2        |
| `vllm/renderers/` 定制渲染器                                                                                                                                                      | 10 个模型专属渲染器、2624 行已删除；`_VLLM_RENDERERS` 仅保留 hf                                                                                                                       | ✅ r2c-3        |
| `vllm/tokenizers/` 定制分词器                                                                                                                                                     | 8 个模型专属分词器、2548 行已删除；保留 hf/mistral（pixtral 引用）/fastokens（env 门控）                                                                                                | ✅ r2c-4        |
| `vllm/parser/` 非 Qwen 解析器                                                                                                                                                     | 27 个模型专属解析器、7049 行已删除；`registered_adapters.py` 仅 Qwen3；保留 harmony（responses API 依赖，gptoss 改懒加载）、response_template + chat_parsing（组合必经路径）、engine/ | ✅ r2c-5        |

分三组执行完毕：**r2a** 定制模型（清 quantization 引用 → 清 warmup 引用 → 删注册映射 → 删目录）；**r2b** 上游模型（先算 import 闭包再删）；**r2c** 解析链五项（模型删干净后的死代码，一项一步）。

### L2 — 平台与后端（已确认仅 CUDA + 文本/VL）（✅ 完成）

| 目标                                                                                 | 说明                                                                                                                                                                                                                      | 状态   |
| ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| `vllm/platforms/`：`rocm.py`、`tpu.py`、`xpu.py`、`cpu.py`、`zen_cpu.py` | 已删除，`platforms/` 仅剩 `cuda.py` + `interface.py` + `__init__.py`（探测只留 CUDA）；`qwen3_5/amd`、`qwen3_5/xpu`、`qwen4_exp/amd` 已同步删除（30 文件/10240 行 + 3412 行）                               | ✅ r3a |
| `csrc/` 本 fork 定制 kernel 与 `csrc/rocm/`、`csrc/cpu/`                       | 已删除（r3b-1 根级 17 文件 + r3b-2 五目录，合计净删约 9.3 万行）；`torch_bindings.cpp`/`ops.h`/`CMakeLists.txt` 已同步。**注意：slim 镜像复用预编译 .so，本轮未做完整源码编译验证，正式部署前需一次完整构建** | ✅ r3b |
| `vllm/v1/attention/backends/`（可选）                                              | 已完成：registry 删除非 CUDA 及已删模型后端条目，删除 14 个非 CUDA 后端文件，并清理 Qwen 运行路径上的失效枚举引用（mm_encoder_attention、qwen2_vl 等）；保留 flash_attn/flashinfer/gdn_attn 等 Qwen 实际用到的后端        | ✅ r3c |
| `vllm/v1/spec_decode/`、`vllm/lora/`、`vllm/multimodal/`                       | **不建议删**：Qwen 的 eagle3/mtp、VL 模型都依赖（保留项，不占轮次）                                                                                                                                                 | 保留   |

分三步执行：**r3a** 纯 Python 平台代码；**r3b** csrc 精简（构建硬耦合，绑定/头文件/CMake 三处一起改）；**r3c** attention 后端精简（可选）。

### L3 — 整体不构建的组件（✅ 完成）

| 目标                                                                                                                                           | 说明                                                                                                                                                                    | 状态     |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| `rust/`（9.9M）                                                                                                                              | 已删除整个目录及构建链路（setup.py、pyproject.toml、Dockerfile、MANIFEST.in、tools/build_rust.* 同步清理）                                                              | ✅ r4a   |
| `vllm/distributed/kv_transfer/` 第三方重型 connector（nixl、mooncake、moriio、umbp、hf3fs、lmcache、flexkv、offloading_connector、hisparse） | 已删除（62 文件/36024 行）；`offloading/`、`mooncake_store/` 因被 kv_offload 和 artifact_store 依赖而保留；`vllm/v1/kv_offload/`、`simple_kv_offload/` 框架保留 | ✅ r4b   |
| `vllm/benchmarks/`                                                                                                                           | 已删除，含 `vllm bench` 子命令（cli/benchmark + cli/main.py 注册）                                                                                                    | ✅ r4c-1 |
| `vllm/usage/`                                                                                                                                | 已删除用量上报模块；`report_usage_stats` 改为空操作，各入口 `UsageContext` 枚举键替换为字符串键（行为不变）                                                         | ✅ r4c-2 |
| `vllm/profiler/`                                                                                                                             | 已删除；`profile()` 显式报 NotImplementedError，其余 profile 路径空转                                                                                                 | ✅ r4c-3 |
| `vllm/tracing/`                                                                                                                              | **保留**（22 处引用，深耦合）                                                                                                                                     | 保留     |

### L4 — 其他可选精简项（协议入口 / MLA / 快照 / Ray）（✅ 完成）

r4 全部完成后的追加轮次，按风险从低到高：

| 目标                                                                                                                                         | 说明                                                                                                                                                                             | 状态   |
| -------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 非 OpenAI 协议入口：`vllm/entrypoints/anthropic/`、`cohere/`、`grpc_server.py`、`mcp/`、`rl/`、`scale_out/`、`speech_to_text/` | 已删除（60 文件/9988 行）；路由注册与 CLI 参数同步清理；`scale_out/token_in_token_out/` 因被 derenderer 依赖而保留                                                             | ✅ r5a |
| `vllm/v1/attention/backends/mla/`                                                                                                          | 已删除 24 个后端实现文件（27 文件/13601 行）；保留 `index_group.py`（qwen4_exp QSA 依赖）、`sparse_utils.py`、`prefill/`（base/registry/selector，attention 配置启动依赖） | ✅ r5b |
| `vllm/snapshot/`、`vllm/ray/`、`vllm/v1/executor/ray_executor_v2.py`                                                                   | 已删除（19 文件/3709 行）；ray 后端显式报 NotImplementedError，`cli/snapshot.py` 与相关引用同步清理                                                                            | ✅ r5c |

分三步执行完毕：**r5a** 非 OpenAI 协议入口（独立模块）；**r5b** MLA 后端（同步注册表）；**r5c** snapshot/ray（单机不需要）。

### L5 — 收尾性清理（✅ 完成）

全部精简完成后的整洁性清理，均不影响运行：

| 目标                              | 说明                                                                                                                     | 状态   |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------ |
| CMakeLists HIP-only 死分支        | 已删除对已删 `csrc/rocm/` 文件的 HIP-only 构建段和 quickreduce 引用，净删 244 行                                       | ✅ r6a |
| 运行时 Rust frontend 遗留环境变量 | 已删除 `VLLM_USE_RUST_FRONTEND`、`VLLM_RUST_FRONTEND_PATH`、`VLLM_USE_RUST_BENCH` 的定义、注册及使用点，净删 89 行 | ✅ r6b |
| 已删模型的残留 config 类          | 已删除 36 个非 Qwen 配置类、3 个专用辅助函数及对应注册项；保留 Qwen、Pixtral 和混合模型初始化所需配置，净删约 1500 行    | ✅ r6c |

三项均为不影响运行的整洁性清理；每步一笔提交 + 一个镜像 tag 验证。

### L6 — 镜像构建优化（✅ 完成）

| 目标                            | 说明                                                                                                                                                                            | 状态   |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| `qwen/Dockerfile.slim` 重复层 | 已改用 BuildKit `RUN --mount=type=bind` 挂载精简源码，在同一条 `RUN` 中完成备份、替换、生成文件还原和临时目录清理；备份目录与临时源码不再分别沉淀为镜像层，最终安装文件不变 | ✅ r7a |

**r7a** 已合并备份与替换层；构建后需对比镜像体积，并验证模型加载与真实请求。需要 BuildKit/buildx，不再兼容已弃用的 legacy builder。

---

## 3. 执行轮次与状态

每轮 = 本机删除+暂存（用户提交）→ GPU 机器构建对应 tag 镜像 → 运行期验证 → 通过再进下一轮。
轮次编号与第 2 节风险层级对应：**L0 = r1 系列、L1 = r2 系列、L2 = r3 系列、L3 = r4 系列**。

| 轮次      | 内容                                                                                                                                                                                              | 状态       |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| r0        | 验证资产：`Dockerfile.slim`、`slim_check.py`、文档                                                                                                                                            | ✅ 已完成  |
| r1a       | 删 `tests/`                                                                                                                                                                                     | ✅ 已完成  |
| r1b       | 删 `docs/`                                                                                                                                                                                      | ✅ 已完成  |
| r1c       | 删 `examples/`、`benchmarks/`                                                                                                                                                                 | ✅ 已完成  |
| r1d-1/2/3 | 删非 Qwen recipes / 非 CUDA docker 文件 / `.buildkite/test_areas`                                                                                                                               | ✅ 已完成  |
| r2a-1～4  | 删 `vllm/models/` 非 Qwen 定制模型（清 quantization 引用 → 清 warmup 引用 → 删注册映射 → 删目录）                                                                                            | ✅ 已完成  |
| r2b       | 删 `vllm/model_executor/models/` 非 Qwen 上游模型 + 同步 `registry.py`（含 expert_substitution 误删恢复）                                                                                     | ✅ 已完成  |
| r2c-1～5  | 解析链精简：reasoning → tool_parsers → renderers → tokenizers → parser，一项一步 + 同步各注册表（含 harmony 懒加载修复）                                                                      | ✅ 已完成  |
| r3a       | L2 平台 Python 代码精简（`platforms/` 非 CUDA + `models/*/amdxpu`）                                                                                                                           | ✅ 已完成  |
| r3b       | L2 `csrc/` 定制 kernel + `csrc/rocm`、`csrc/cpu` 删除 + 同步 `torch_bindings.cpp`/`ops.h`/`CMakeLists.txt`（slim 镜像复用预编译 .so，未做完整源码编译验证，正式部署前需一次完整构建） | ✅ 已完成  |
| r3c       | L2（可选）attention 后端精简                                                                                                                                                                      | ✅ 已完成  |
| r4a       | L3 `rust/` 前端：已删除整个目录及构建链路（setup.py/pyproject/Dockerfile/MANIFEST/tools 同步清理）                                                                                              | ✅ 已完成  |
| r4b       | L3 KV connector 保守裁剪（删除第三方重型实现，框架保留）                                                                                                                                          | ✅ 已完成  |
| r4c-1     | L3 删除 `vllm/benchmarks/` 及 `vllm bench` 子命令                                                                                                                                             | ✅ 已完成  |
| r4c-2     | L3 删除 `vllm/usage/` 用量上报模块并清理各入口引用                                                                                                                                              | ✅ 已完成  |
| r4c-3     | L3 删除 `vllm/profiler/` 并清理引擎侧引用                                                                                                                                                       | ✅ 已完成  |
| r5a       | L4 非 OpenAI 协议入口（anthropic/cohere/grpc/mcp/rl/scale_out/speech_to_text）删除 + 路由注册同步                                                                                                 | ✅ 已完成  |
| r5b       | L4 `vllm/v1/attention/backends/mla/` 后端精简 + registry/selector 同步                                                                                                                          | ✅ 已完成  |
| r5c       | L4 `vllm/snapshot/` + `vllm/ray/` + `ray_executor_v2.py` 删除                                                                                                                               | ✅ 已完成  |
| r6a       | L5 CMakeLists HIP-only 死分支清理                                                                                                                                                                 | ✅ 已完成  |
| r6b       | L5 运行时 Rust frontend 遗留环境变量清理                                                                                                                                                          | ✅ 已完成  |
| r6c       | L5 已删模型的残留 config 类清理                                                                                                                                                                   | ✅ 已完成  |
| r7a       | L6 使用 BuildKit bind mount 合并 slim 镜像备份与替换层，消除重复数据层                                                                                                                            | ✅ 已完成  |

**全部轮次已完成**：L0（资产）→ L1（模型与解析链）→ L2（平台与后端）→ L3（组件）→ L4（可选模块）→ L5（收尾清理）→ L6（镜像构建优化）。后续事项：

1. **完整源码构建验证**：r3b 的 csrc 删除未经过完整编译验证（slim 镜像复用预编译 .so），正式部署前务必在 GPU 机器做一次完整源码构建。已修复 `docker/Dockerfile` 中对已删 `examples/`、`benchmarks/` 的 COPY 引用，并移除因此不可用的 `vllm-sagemaker` 阶段；删除 r6a 遗留的 Legacy `_C` HIP 构建块，修复其中未闭合 `set(VLLM_EXT_SRC` 导致的 CMake 解析错误；清理已删 MiniMax-M3 kernel 的专用 CMake 编译配置，同时保留公共 CUDA gencode 设置；移除已删 FlashKDA 扩展在 `setup.py` 和 CI 中的构建、打包引用。完整编译与运行结果待服务器验证。

---

## 4. 每轮验证操作（GPU 机器）

```bash
# 0. 同步代码（本机已提交并推送后）
git pull

# 1. 构建镜像（构建上下文必须是仓库根；代理地址按实际改，不需要代理就去掉两个 --build-arg）
docker build \
  --build-arg HTTP_PROXY=http://192.168.1.104:7890 \
  --build-arg HTTPS_PROXY=http://192.168.1.104:7890 \
  -f qwen/Dockerfile.slim -t vllm-slim:rN .
```

**验证方式 A（起服务 + 真实请求，推荐）**：

```bash
docker run -it --rm --name Qwen38-27B-test --gpus all --ipc=host -p 8000:8000 \
  -v /data/models/Qwen3.8-27B:/model --entrypoint vllm vllm-slim:rN \
  serve /model --served-model-name Qwen3.8-27B --tensor-parallel-size 1 \
  --max-model-len 248320 --max-num-seqs 32 --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --host 0.0.0.0 --port 8000

# 另开终端，看到 Application startup complete 后：
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"你好，用一句话介绍杭州"}]}'
# 期望：返回正常文本；VL 模型另验一条带 image_url 的图文请求
```

**验证方式 B（快速冒烟，离线 generate）**：

```bash
docker run --rm --gpus all -v /data/models/Qwen3.8-27B:/model \
  vllm-slim:rN --model /model
# 期望结尾输出：SLIM_CHECK PASSED（退出码 0）
```

**完整源码构建（验证 C++/CUDA 编译链路）**：

slim 镜像只替换 Python 并复用预编译扩展，不能验证 `csrc/` 和 CMake 修改。完整构建使用 `docker/Dockerfile` 的 `vllm-openai` 目标；`VLLM_USE_PRECOMPILED=""` 禁止复用预编译 wheel，`--no-cache-filter csrc-build` 强制实际重编扩展：

```bash
docker build \
  --build-arg HTTP_PROXY=http://192.168.1.104:7890 \
  --build-arg HTTPS_PROXY=http://192.168.1.104:7890 \
  --build-arg max_jobs=2 \
  --build-arg nvcc_threads=8 \
  --build-arg VLLM_USE_PRECOMPILED="" \
  --no-cache-filter csrc-build \
  -f docker/Dockerfile \
  --target vllm-openai \
  -t vllm-qwen:source-full-build .
```

构建参数中的代理用于 Dockerfile 内的下载；若拉取基础镜像时在 `auth.docker.io` 超时，还需单独给 Docker 守护进程配置代理。构建成功后，将验证方式 A 中的镜像替换为 `vllm-qwen:source-full-build`，确认模型加载和真实请求均正常。

## 5. 失败回退

```bash
# 代码回退（本机，由用户执行）
git revert <该轮 commit>        # 或 git reset --hard HEAD~1（未推送时）

# 镜像回退（GPU 机器）
docker run ... vllm-slim:r<N-1> ...   # 回到上一轮通过的镜像
```

---

## 6. 注意事项

**精简操作相关**

1. **注册表是安全边界**：`registry.py`、`reasoning/__init__.py`、`tool_parsers/__init__.py`、`renderers/registry.py`、`tokenizers/registry.py` 都是懒加载——先删注册项，再用 `grep -r "模块名" vllm/` 确认无引用后删文件。注意除注册表外的**无条件 import**（如 `kernel_warmup.py` 对 deepseek_v41 的引用）。
2. **公共依赖不可删**：`vllm/model_executor/layers/`、`vllm/models/common/`、各 `interfaces.py`/`utils.py`、attention backend 的 `registry.py`/`selector.py` 框架代码。
3. **C++ 侧是唯一硬耦合**：Python 侧删除是惰性的，但 `torch_bindings.cpp` 里注册的算子若在 `.cu` 中不存在会直接编译失败——csrc 精简必须绑定、头文件、CMake 三处一起改。
4. **权衡**：删得越狠，与上游 vLLM rebase/merge 的冲突越少，但删除 `registry.py` 行本身会成为每次 sync 的冲突点。替代方案是不删代码、只裁剪构建与打包（wheel 排除 tests/docs/examples），维护成本最低。
5. 每轮验证通过后再开始下一轮；不要合并多轮一次验证，否则难以定位问题轮次。

**r2 踩坑记录**（后续轮次参照）

- **函数内 import ≠ 不执行**：`initialize_model`、`get_quantization_config` 等每次启动都跑的函数，其内部 import 也是硬依赖。判断标准不是"import 写在哪"，而是"这段代码在 Qwen 启动路径上会不会跑到"。
- 误删后恢复的基础设施：`model_executor/models/expert_substitution.py`（模型加载必经）、`tool_parsers/` 的 `streaming.py`/`structural_tag_registry.py`/`tool_strict_level.py`（解析框架与 CLI 参数依赖）。删目录前应先排查同名目录下的"非模型"工具文件。
- `parser/harmony.py` 被 `parser/__init__.py` 和 responses API 模块级引用，保留文件、其 gptoss 依赖改懒加载；`parser/response_template*.py` + `chat_parsing/` 是 parser_manager 组合解析器的必经路径，保留。
- `tokenizers/mistral.py` 被保留的 `pixtral.py`（Qwen VL 依赖）引用，不能按"mistral 是非 Qwen 模型"直接删。
- `qwen4_exp/common/ngram_embedding.py` 对已删 deepseek_v41 engram 的依赖已改懒加载 + ImportError 回退；`qwen3_5/amd` 对 minimax_m3 的依赖已随 r3a-1 删 amd 目录解决。

**r3 补充**：

- 删除后端枚举成员时，要同时清理"运行时会执行的集合成员/字典键"引用——Qwen 自己的文件（`qwen2_vl.py`、`qwen2_5_vl.py`、`mm_encoder_attention.py`）也引用了 `ROCM_AITER_FA`，不是只有被删模型的文件才引用。
- `nvfp4_ds_mla_cache.h` 被保留的 `cache_kernels.cu` include，头文件保留、仅删 .cu 与 op 注册。
- CMake HIP-only 死分支及 quickreduce 引用已在 r6a 清理；ROCm 构建不再支持。
- **r4a 已直接删除 `rust/` 目录及构建链路**（setup.py、pyproject.toml、Dockerfile、MANIFEST.in、tools/build_rust.* 同步清理）；运行时遗留的 `VLLM_USE_RUST_FRONTEND` 等环境变量也已在 r6b 删除。

**Dockerfile.slim 机制相关**（已踩过的坑，勿回退这些设计）

6. `FROM` 固定为 `vllm/vllm-openai:v0.33.0`——其 torch 2.14.0 与 `pyproject.toml` 匹配；`latest`（0.28.0/torch 2.13）与仓库代码不兼容。
7. 替换包时必须还原三类**不在 git 仓库里**的文件：`*.so` 编译产物、`vllm_flash_attn/` 与 `third_party/` 下构建期由 setup.py 拷入的 Python 文件、`_version.py`。漏还原会报各种 `ModuleNotFoundError`。
8. fork 的 qwen3_5 GDN kernel 依赖 `flashinfer-python==0.7.4` 的新参数（`checkpoint_state_indices`），Dockerfile 中 pip 升级不可省略；构建期下载需要代理时用 `--build-arg HTTP_PROXY/HTTPS_PROXY` 传入，不要写进 Dockerfile。
9. **没有构建期 import 冒烟检查**（该构建环境下 MKL 会误报），验证统一在运行期；镜像 ENTRYPOINT 是 `slim_check.py`，起服务要用 `--entrypoint vllm` 覆盖。
10. r7a 已使用 BuildKit bind mount 在同一 `RUN` 中完成备份、替换和清理，备份与临时源码不再形成独立层；构建需要 buildx，实际体积变化在 GPU 机器对比 `r6c` 与 `r7a` 镜像确认。
11. **最终静态扫描结论**：以基线 `c2cc003c5b` 对比，现存代码中共有 117 处指向已删模块的 import，其中 8 处模块级、109 处嵌套。经逐一追踪加载链，**全部为休眠代码**（ROCm/已删模型专属分支，Qwen 不触发），无需再修。后续若再报 ModuleNotFoundError，按"谁 import 它、在哪个分支"定位即可。
