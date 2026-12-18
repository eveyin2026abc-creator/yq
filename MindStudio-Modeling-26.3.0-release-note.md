# MindStudio Modeling 26.3.0 版本发布说明

*发布日期：2026-12-14（以分支 `26.3.0` 最新提交为准；最近构建标签 `tag_MindStudio_26.3.0.B070_001` 创建于 2026-12-02。正式发布件日期以版本发布流程为准）*

## 1. 版本概述

MindStudio Modeling（msModeling）26.3.0 是面向昇腾 AI 处理器的推理性能仿真与服务寻优版本，主要服务模型适配、部署评估和实测调优人员。本说明依据 [2026 Q4 Roadmap](https://gitcode.com/Ascend/msmodeling/issues/559)，整理 `26.3.0` 相对 `26.2.0` 已合入的用户可见能力，内容截至 2026-12-14。核心亮点如下：

- 扩展重点模型仿真，新增 DeepSeek-V4.1-Flash、Qwen3.8-Flash-Next、Step 5 Preview 和 Ling-3.0-flash-VL，并接入 MiniMax M2 与 MiniMax M3.1 的 DSpark 草稿。
- 补齐部署前分析链路：KV Cache 卸载、共享专家多流重叠、分项显存与峰值，以及 beta 状态的 HIF8 量化。
- 降低重复评估成本。模板图可预存复用，Web UI 提供 benchmark 模式，吞吐寻优可限制最大并发，并可根据业务负载做容量规划。
- 接入 DeepSeek V4、Kimi K3 的实测算子数据，并提供实测算子扩样 Skill。
- OptiX 支持多机混部与多机 PD 分离的 Agent 寻优，并可衔接 AISBench Auto、PD 配比自动锁搜和并发扫描。

## 2. 配套关系

仿真与实测分开描述。模型仿真不绑定固定驱动、固件和 CANN，没有真实硬件也可以运行。OptiX 实测跟随目标部署环境。

| 软件/硬件 | 版本要求 | 说明 |
| --- | --- | --- |
| 产品型号 | Atlas 800 A2/A3；Atlas 350/850/850E/950（A5） | 依据支持矩阵中的内置设备画像，也支持自定义设备画像 |
| 操作系统 | Linux、macOS、Windows | 在线安装、离线安装和源码安装均提供入口。源码构建使用 MindStudio 统一构建镜像，基础系统为 openEuler |
| 驱动版本 | 仿真不依赖固定驱动 | OptiX 实测跟随目标推理服务的驱动版本 |
| 固件版本 | 仿真不依赖固定固件 | OptiX 实测跟随目标推理服务的固件版本 |
| CANN版本 | 仿真不依赖固定 CANN | 源码构建以《MindStudio 统一构建镜像制作指南》26.3.0 中的 CANN 版本为准。OptiX 实测跟随目标部署栈 |
| Python版本 | 3.10 及以上 | `requires-python = ">=3.10"` |
| PyTorch版本 | 2.8 至 2.10 | `torch>=2.8,<=2.10`，`torchvision>=0.23.0` |
| 依赖三方库 | transformers 5.16.x | `transformers>=5.16.0,<5.17.0`。Qwen3.8-Flash-Next 需要 transformers 5.16 及以上 |
| 依赖三方库 | diffusers 0.38.0 及以上 | `diffusers>=0.38.0`，用于图像与视频生成仿真 |
| 依赖三方库 | FastAPI、uvicorn | Web UI 后端为 FastAPI。本版本安装依赖不再包含 Gradio |
| 推理引擎 | 随 OptiX 目标环境 | vLLM、MindIE 使用已部署环境。OptiX 必须与 msModeling 仿真环境分开安装，不要在仿真虚拟环境中安装 vLLM |

## 3. 新增特性

| 序号 | 特性名称 | 特性描述 | 关联 Issue/PR |
| --- | --- | --- | --- |
| 1 | DeepSeek-V4.1-Flash | 支持文本与图像输入的编译、仿真和结构校验，覆盖声明范围内的 Prefill、Decode、量化、并行与显存分析。 | [!890](https://gitcode.com/Ascend/msmodeling/merge_requests/890) |
| 2 | Qwen3.8-Flash-Next | 按正式配置完成模型画像和前向适配，贯通 Prefill、Decode 编译与仿真。使用前需确认 transformers 版本不低于 5.16。 | [!1032](https://gitcode.com/Ascend/msmodeling/merge_requests/1032) |
| 3 | Step 5 Preview 与 Ling-3.0-flash-VL | Step 5 Preview 支持文本与视觉输入仿真。Ling-3.0-flash-VL 提供结构级多模态仿真，覆盖单图/多图、M-RoPE 和视觉塔；PP 大于 1 暂不支持，数值级 M-RoPE 与实测对齐不在本阶段。 | [!1018](https://gitcode.com/Ascend/msmodeling/merge_requests/1018)、[!1027](https://gitcode.com/Ascend/msmodeling/merge_requests/1027)、[!1053](https://gitcode.com/Ascend/msmodeling/merge_requests/1053) |
| 4 | MiniMax M2 与 M3.1 DSpark | 支持矩阵补充 MiniMax M2。MiniMax M3.1 接入 DSpark 草稿配置，Web UI 模型选项包含 MiniMax-M3.1-Flash。 | [!1126](https://gitcode.com/Ascend/msmodeling/merge_requests/1126) |
| 5 | HIF8 量化（beta） | 在 A5 上为 Dense Linear、Attention 线性投影和 MoE 专家 GMM 提供 HIF8 仿真，并可配置 Attention/KV 量化。DeepSeek V4 支持 HIF8 KV Cache。MiMo V2 Flash 不支持 HIF8 KV Cache，CLI 与 Web UI 会在配置阶段拒绝该组合。 | [!1044](https://gitcode.com/Ascend/msmodeling/merge_requests/1044)、[!1070](https://gitcode.com/Ascend/msmodeling/merge_requests/1070)、[!1311](https://gitcode.com/Ascend/msmodeling/merge_requests/1311) |
| 6 | KV Cache 卸载 | 在吞吐寻优中计入 Decode 稀疏和 Prefill 分层 KV 卸载的显存与传输代价，用于观察 TTFT、TPOT 和并发上限变化。当前面向 GLM-5.2 等 DSA indexer 模型；indexer 缓存常驻设备，且与 PP 大于 1 互斥。 | [!784](https://gitcode.com/Ascend/msmodeling/merge_requests/784) |
| 7 | 共享专家多流重叠 | 将共享专家分支放到独立 stream，与路由分支按阶段重叠，掩盖不掉的时间在路由侧显示为等待。通过 `--compilation-config multistream_overlap_shared_expert` 启用；检测到 `dispatch_ffn_combine` 融合时默认让位。 | [!1090](https://gitcode.com/Ascend/msmodeling/merge_requests/1090) |
| 8 | 显存分项与峰值 | 统一权重、激活、KV Cache、临时 Buffer、通信 Workspace、并行切分和卸载的生命周期，输出总占用、主要分项、峰值和余量。 | [!1097](https://gitcode.com/Ascend/msmodeling/merge_requests/1097) |
| 9 | 模板图预存与复用 | 按模型、配置、软件栈和设备画像缓存模板图。相同配置可复用，配置或版本变化后失效，缓存损坏时可以重建。无 NPU 时也可以获取图并用于服务化评估。 | [!1030](https://gitcode.com/Ascend/msmodeling/merge_requests/1030)、[!1118](https://gitcode.com/Ascend/msmodeling/merge_requests/1118) |
| 10 | Benchmark 模式 | Web UI 可配置模型、硬件、性能模型、长度、并发和并行策略，支持单 case 与参数组合批量运行、基线对比和结构化导出。单项失败不会中断其余任务。 | [!1046](https://gitcode.com/Ascend/msmodeling/merge_requests/1046) |
| 11 | 最大并发与容量规划 | 吞吐寻优可限制请求并发；未配置时保持原有行为。容量规划根据请求速率、输入输出长度、TTFT/TPOT 和容量余量，给出单实例能力、建议实例数、总卡数和规划容量。 | [!1017](https://gitcode.com/Ascend/msmodeling/merge_requests/1017)、[!927](https://gitcode.com/Ascend/msmodeling/merge_requests/927) |
| 12 | 实测算子扩样与重点模型数据 | 按缺口生成增量采集任务，并衔接补采、质检、入库和查询回放。DeepSeek V4、Kimi K3 的关键算子实测数据可经生产查询用于仿真。 | [!1115](https://gitcode.com/Ascend/msmodeling/merge_requests/1115)、[!1129](https://gitcode.com/Ascend/msmodeling/merge_requests/1129)、[!1130](https://gitcode.com/Ascend/msmodeling/merge_requests/1130)、[!1120](https://gitcode.com/Ascend/msmodeling/merge_requests/1120) |
| 13 | 多机 Agent 寻优与 AISBench Auto | Agent 可完成多机混部和多机 PD 分离的拉起、实测、记录和逐轮调整，并保留候选、约束和选择依据。PSO 支持 PD 配比自动锁搜；Agent 可做并发扫描和 SLO 定档；AISBench 可自动完成 PD 分离寻优中的压测衔接。 | [!998](https://gitcode.com/Ascend/msmodeling/merge_requests/998)、[!1037](https://gitcode.com/Ascend/msmodeling/merge_requests/1037)、[!1088](https://gitcode.com/Ascend/msmodeling/merge_requests/1088)、[!1077](https://gitcode.com/Ascend/msmodeling/merge_requests/1077)、[!1013](https://gitcode.com/Ascend/msmodeling/merge_requests/1013)、[!1152](https://gitcode.com/Ascend/msmodeling/merge_requests/1152) |

## 4. 变更说明

| 序号 | 变更内容 | 变更影响 | 关联 Issue/PR |
| --- | --- | --- | --- |
| 1 | 安装依赖移除 Gradio | 安装包不再依赖 Gradio。Web UI 继续使用已有的 Vue 3 与 FastAPI。源码安装以 `pyproject.toml` 和 `uv.lock` 为准。 | [!848](https://gitcode.com/Ascend/msmodeling/merge_requests/848) |
| 2 | Web UI 启动方式 | Web UI 仅支持从源码安装启动，通过 whl 安装后不能启动 Web UI。需要使用页面时，请按安装指南从仓库源码启动。 | [!1313](https://gitcode.com/Ascend/msmodeling/merge_requests/1313) |
| 3 | Web UI 隐藏旧的独立 MTP 入口 | 文本生成和吞吐寻优页面不再单独展示旧的 MTP token 与接受率字段。投机解码通过 MTP、DFlash、DSpark 的统一配置使用。 | [!1138](https://gitcode.com/Ascend/msmodeling/merge_requests/1138) |

## 5. 修复缺陷

| 序号 | 问题描述 | 影响范围 | 关联 Issue/PR |
| --- | --- | --- | --- |
| 1 | 修复缩层仿真缺少 Kimi KDA 缓存统计键的问题。缩层后可以继续统计 KDA 缓存显存。 | Kimi 缩层仿真 | [!1207](https://gitcode.com/Ascend/msmodeling/merge_requests/1207) |
| 2 | 修复容量规划中 Prefill 回退 QPS 的分母，以及 Kimi-K3 在非法 MLA TP 下直接崩溃的问题。非法候选会被跳过，并说明为什么没有可行解。 | `throughput_optimizer` 容量规划 | [!1221](https://gitcode.com/Ascend/msmodeling/merge_requests/1221)、[!1233](https://gitcode.com/Ascend/msmodeling/merge_requests/1233) |
| 3 | 修复本地模型目录无法命中模板图的问题，并把模板图激活显存计入结果。同步重建 GLM-5.3、DeepSeek-V4-Pro 和 Kimi-K3 模板。 | 模板图复用与显存结果 | [!1181](https://gitcode.com/Ascend/msmodeling/merge_requests/1181)、[!1131](https://gitcode.com/Ascend/msmodeling/merge_requests/1131) |
| 4 | 修复 DeepSeek V4 的 wo_b 量化对齐、仿真切片和 A3 实测查询回放。已采集的 V4 算子可以用于生产查询。 | DeepSeek V4 仿真与实测数据 | [!864](https://gitcode.com/Ascend/msmodeling/merge_requests/864)、[!1129](https://gitcode.com/Ascend/msmodeling/merge_requests/1129)、[!1130](https://gitcode.com/Ascend/msmodeling/merge_requests/1130) |
| 5 | 单个候选编译失败时跳过该候选，不再让整次吞吐搜索中断。 | `serving_cast` 多候选搜索 | [!1329](https://gitcode.com/Ascend/msmodeling/merge_requests/1329) |
| 6 | 修复 OptiX 僵尸进程未清理、Agent 中断后无法继续、PD 搜索预算与超时，以及重新采集时静默丢掉 `search_space` 的问题。 | OptiX Agent 与 PD 分离寻优 | [!1259](https://gitcode.com/Ascend/msmodeling/merge_requests/1259)、[!1273](https://gitcode.com/Ascend/msmodeling/merge_requests/1273)、[!1275](https://gitcode.com/Ascend/msmodeling/merge_requests/1275) |
| 7 | Web UI 一次任务的多 case 组合超过 32 个时返回 400，并提示收窄多值字段。该上限同时避免超大笛卡尔积耗尽内存。常规的少量设备或批量对比不受影响。 | Web UI 的文本生成、视频生成和吞吐寻优 | [!1260](https://gitcode.com/Ascend/msmodeling/merge_requests/1260) |

## 6. 已知问题

不涉及。

Ling-3.0-flash-VL 的 PP 大于 1、HIF8 的 beta 状态，以及 MiMo V2 Flash 不支持 HIF8 KV Cache，均已写在新增特性中，不作为未修复缺陷。

## 7. 致谢

感谢以下贡献者对本版本的贡献：

| 序号 | 贡献者 | 贡献内容 | 关联 PR |
| --- | --- | --- | --- |
| 1 | @lutean | DeepSeek-V4.1-Flash 仿真 | [!890](https://gitcode.com/Ascend/msmodeling/merge_requests/890) |
| 2 | @yuyinkai1 | Qwen3.8-Flash-Next 适配 | [!1032](https://gitcode.com/Ascend/msmodeling/merge_requests/1032) |
| 3 | @hanxinlong1999 | KV Cache 卸载与 Bailing V3 VL | [!784](https://gitcode.com/Ascend/msmodeling/merge_requests/784)、[!1027](https://gitcode.com/Ascend/msmodeling/merge_requests/1027) |
| 4 | @hepeixian | HIF8 量化与 DeepSeek V4 实测数据 | [!1044](https://gitcode.com/Ascend/msmodeling/merge_requests/1044)、[!1130](https://gitcode.com/Ascend/msmodeling/merge_requests/1130) |
| 5 | @jhon-117 | 共享专家多流重叠 | [!1090](https://gitcode.com/Ascend/msmodeling/merge_requests/1090) |
| 6 | @ChenHuiwen | 显存分项与峰值计算 | [!1097](https://gitcode.com/Ascend/msmodeling/merge_requests/1097) |
| 7 | @Hudingyi | 容量规划，以及 Bailing V3 VL 服务化仿真 | [!927](https://gitcode.com/Ascend/msmodeling/merge_requests/927)、[!1053](https://gitcode.com/Ascend/msmodeling/merge_requests/1053) |
| 8 | @Layabout__ | 无 NPU 模板图获取与复用 | [!1030](https://gitcode.com/Ascend/msmodeling/merge_requests/1030) |
| 9 | @jia_ya_nan | Kimi-K3 模板图与模板身份匹配 | [!1118](https://gitcode.com/Ascend/msmodeling/merge_requests/1118)、[!1181](https://gitcode.com/Ascend/msmodeling/merge_requests/1181) |
| 10 | @zwt__ | Benchmark 模式，以及多 case 组合上限 | [!1046](https://gitcode.com/Ascend/msmodeling/merge_requests/1046)、[!1260](https://gitcode.com/Ascend/msmodeling/merge_requests/1260) |
| 11 | @wendellX | 多机混部与多机 PD 分离 Agent 寻优 | [!998](https://gitcode.com/Ascend/msmodeling/merge_requests/998)、[!1037](https://gitcode.com/Ascend/msmodeling/merge_requests/1037) |
| 12 | @tt0cool | PD 配比自动锁搜与 AISBench Auto | [!1088](https://gitcode.com/Ascend/msmodeling/merge_requests/1088)、[!1152](https://gitcode.com/Ascend/msmodeling/merge_requests/1152) |
| 13 | @wangshen001 | Kimi K3 实测算子接入与缩层缓存修复 | [!1120](https://gitcode.com/Ascend/msmodeling/merge_requests/1120)、[!1207](https://gitcode.com/Ascend/msmodeling/merge_requests/1207) |
| 14 | @zhenghaojie | 实测算子扩样 Skill | [!1115](https://gitcode.com/Ascend/msmodeling/merge_requests/1115) |
