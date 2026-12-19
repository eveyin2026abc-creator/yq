# MindStudio Modeling 26.3.0 版本发布说明

## 1. 版本概述

MindStudio Modeling 26.3.0 是面向昇腾 AI 处理器的推理性能仿真与服务寻优版本，主要服务于模型适配、性能预研、容量规划和大模型服务化调优场景。核心亮点如下：

- 扩展重点模型仿真，新增 DeepSeek-V4.1-Flash、Qwen3.8-Flash-Next、Step 5 Preview 和 Ling-3.0-flash-VL，并接入 MiniMax M2 与 MiniMax M3.1 的 DSpark 草稿。
- 补齐部署前分析链路，支持 KV Cache 卸载、共享专家多流重叠、分项显存与峰值，以及 HIF8 量化仿真。
- 降低重复评估成本。模板图可预存复用，Web UI 提供 benchmark 模式，吞吐寻优可限制最大并发，并可根据业务负载做容量规划。
- 接入 DeepSeek V4、Kimi K3 的实测算子数据，并提供实测算子扩样 Skill。
- OptiX 支持多机混部和多机 PD 分离的 Agent 寻优，并可衔接 AISBench Auto、PD 配比自动锁搜和并发扫描。

## 2. 配套关系

仿真本身不绑定真实硬件栈。驱动、固件和 CANN 只在源码构建镜像或 OptiX 实测部署时按目标环境配套。

| 软件/硬件 | 版本要求 | 说明 |
| --- | --- | --- |
| 产品型号 | Atlas 800 A2/A3；Atlas 350/850/850E/950（A5） | 按支持矩阵与内置设备画像整理，同时支持自定义设备画像 |
| 操作系统 | Linux；macOS；Windows | 在线安装与离线安装覆盖这三类系统。源码构建使用 MindStudio 统一构建镜像，基础系统为 openEuler |
| 驱动版本 | 不依赖固定驱动版本 | 模型仿真可在无真实硬件驱动的环境下运行。OptiX 实测跟随目标部署环境的驱动 |
| 固件版本 | 不依赖固定固件版本 | 模型仿真可在无真实硬件固件的环境下运行。OptiX 实测跟随目标部署环境的固件 |
| CANN 版本 | 不依赖固定 CANN 版本 | 模型仿真可在未安装 CANN 的环境下运行。源码构建以统一构建镜像中的 CANN 为准。OptiX 实测跟随目标部署栈 |
| Python 版本 | 3.10 及以上 | 安装与运行要求 |
| PyTorch 版本 | 2.8 至 2.10 | 同时需要 `torchvision>=0.23.0` |
| transformers 版本 | 5.16.0 及以上，低于 5.17.0 | Qwen3.8-Flash-Next 等模型依赖该版本区间的配置与返回值契约 |
| diffusers 版本 | 0.38.0 及以上 | 图像生成与视频生成仿真依赖 |
| 推理引擎 | vLLM、MindIE 等 | 仅用于 OptiX 服务化实测寻优，安装在系统部署环境，不装进 msModeling 虚拟环境。具体版本遵循推理引擎官方配套 |
| 许可证 | 木兰宽松许可证第 2 版（MulanPSL2） | 见仓库许可证声明 |

## 3. 新增特性

| 序号 | 特性名称 | 特性描述 | 关联 Issue/PR |
| --- | --- | --- | --- |
| 1 | DeepSeek-V4.1-Flash 仿真 | 支持文本与图像输入的编译、仿真和结构校验，覆盖 Prefill、Decode、量化、并行与显存分析。 | [!890](https://gitcode.com/Ascend/msmodeling/merge_requests/890) |
| 2 | Qwen3.8-Flash-Next | 按正式配置完成模型画像和前向适配，贯通 Prefill、Decode 编译与仿真。使用前需确认 transformers 版本不低于 5.16。 | [!1032](https://gitcode.com/Ascend/msmodeling/merge_requests/1032) |
| 3 | Step 5 Preview 与 Ling-3.0-flash-VL | Step 5 Preview 支持文本与视觉输入仿真。Ling-3.0-flash-VL 提供结构级多模态仿真，覆盖单图/多图、M-RoPE 和视觉塔；PP 大于 1 暂不支持。 | [!1018](https://gitcode.com/Ascend/msmodeling/merge_requests/1018)、[!1027](https://gitcode.com/Ascend/msmodeling/merge_requests/1027)、[!1053](https://gitcode.com/Ascend/msmodeling/merge_requests/1053) |
| 4 | MiniMax M2 与 M3.1 DSpark | 支持矩阵补充 MiniMax M2。MiniMax M3.1 接入 DSpark 草稿配置，Web UI 可选择 MiniMax-M3.1-Flash。 | [!1126](https://gitcode.com/Ascend/msmodeling/merge_requests/1126) |
| 5 | HIF8 量化（beta） | 在 A5 上为 Dense Linear、Attention 线性投影和 MoE 专家 GMM 提供 HIF8 仿真，并可配置 Attention/KV 量化。DeepSeek V4 支持 HIF8 KV Cache。MiMo V2 Flash 不支持 HIF8 KV Cache，CLI 与 Web UI 会在配置阶段拒绝该组合。 | [!1044](https://gitcode.com/Ascend/msmodeling/merge_requests/1044)、[!1070](https://gitcode.com/Ascend/msmodeling/merge_requests/1070)、[!1311](https://gitcode.com/Ascend/msmodeling/merge_requests/1311) |
| 6 | KV Cache 卸载 | 在吞吐寻优中计入 Decode 稀疏和 Prefill 分层 KV 卸载的显存与传输代价，用于观察 TTFT、TPOT 和并发上限变化。当前面向 GLM-5.2 等 DSA indexer 模型，且与 PP 大于 1 互斥。 | [!784](https://gitcode.com/Ascend/msmodeling/merge_requests/784) |
| 7 | 共享专家多流重叠 | 将共享专家分支放到独立 stream，与路由分支按阶段重叠。通过 `--compilation-config multistream_overlap_shared_expert` 启用。 | [!1090](https://gitcode.com/Ascend/msmodeling/merge_requests/1090) |
| 8 | 显存分项与峰值 | 统一权重、激活、KV Cache、临时 Buffer、通信 Workspace、并行切分和卸载的生命周期，输出总占用、主要分项、峰值和余量。 | [!1097](https://gitcode.com/Ascend/msmodeling/merge_requests/1097) |
| 9 | 模板图预存与复用 | 按模型、配置、软件栈和设备画像缓存模板图。相同配置可复用，配置或版本变化后失效。无 NPU 时也可以获取图并用于服务化评估。 | [!1030](https://gitcode.com/Ascend/msmodeling/merge_requests/1030)、[!1118](https://gitcode.com/Ascend/msmodeling/merge_requests/1118) |
| 10 | Benchmark 模式 | Web UI 可配置模型、硬件、性能模型、长度、并发和并行策略，支持单 case 与参数组合批量运行、基线对比和结构化导出。 | [!1046](https://gitcode.com/Ascend/msmodeling/merge_requests/1046) |
| 11 | 最大并发与容量规划 | 吞吐寻优可通过 `--max-concurrency` 限制请求并发。容量规划根据目标 QPS 和 SLO，给出满足约束的最少卡数与部署建议。 | [!1017](https://gitcode.com/Ascend/msmodeling/merge_requests/1017)、[!927](https://gitcode.com/Ascend/msmodeling/merge_requests/927) |
| 12 | 实测算子扩样与重点模型数据 | 按缺口生成增量采集任务，并衔接补采、质检、入库和查询回放。DeepSeek V4、Kimi K3 的关键算子实测数据可用于仿真。 | [!1115](https://gitcode.com/Ascend/msmodeling/merge_requests/1115)、[!1129](https://gitcode.com/Ascend/msmodeling/merge_requests/1129)、[!1130](https://gitcode.com/Ascend/msmodeling/merge_requests/1130)、[!1120](https://gitcode.com/Ascend/msmodeling/merge_requests/1120) |
| 13 | 多机 Agent 寻优 | Agent 可完成多机混部和多机 PD 分离的拉起、实测、记录和逐轮调整，并保留候选、约束和选择依据。 | [!998](https://gitcode.com/Ascend/msmodeling/merge_requests/998)、[!1037](https://gitcode.com/Ascend/msmodeling/merge_requests/1037) |
| 14 | PD 配比锁搜、并发扫描与 AISBench Auto | PSO 支持 PD 配比自动锁搜；Agent 可做并发扫描和 SLO 定档；AISBench 可自动完成 PD 分离寻优中的压测衔接。 | [!1088](https://gitcode.com/Ascend/msmodeling/merge_requests/1088)、[!1077](https://gitcode.com/Ascend/msmodeling/merge_requests/1077)、[!1013](https://gitcode.com/Ascend/msmodeling/merge_requests/1013)、[!1152](https://gitcode.com/Ascend/msmodeling/merge_requests/1152) |

## 4. 变更说明

| 序号 | 变更内容 | 变更影响 | 关联 Issue/PR |
| --- | --- | --- | --- |
| 1 | 安装依赖移除 Gradio | 安装包不再依赖 Gradio。Web UI 继续使用 Vue 3 与 FastAPI。源码安装以 `pyproject.toml` 和 `uv.lock` 为准。 | [!848](https://gitcode.com/Ascend/msmodeling/merge_requests/848) |
| 2 | Web UI 启动方式 | **不兼容变更**：Web UI 仅支持从源码安装启动，通过 whl 安装后不能启动 Web UI。需要使用页面时，请按安装指南从仓库源码启动。 | [!1313](https://gitcode.com/Ascend/msmodeling/merge_requests/1313) |
| 3 | Web UI 隐藏旧的独立 MTP 入口 | 文本生成和吞吐寻优页面不再单独展示旧的 MTP token 与接受率字段。投机解码通过 MTP、DFlash、DSpark 的统一配置使用。 | [!1138](https://gitcode.com/Ascend/msmodeling/merge_requests/1138) |
| 4 | Web UI 多 case 组合上限 | 一次任务的多 case 组合最多 32 个。超过上限时返回 400，并提示收窄多值字段。常规的少量设备或批量对比不受影响。 | [!1260](https://gitcode.com/Ascend/msmodeling/merge_requests/1260) |

## 5. 修复缺陷

| 序号 | 问题描述 | 影响范围 | 关联 Issue/PR |
| --- | --- | --- | --- |
| 1 | 修复缩层仿真缺少 Kimi KDA 缓存统计键的问题。缩层后可以继续统计 KDA 缓存显存。 | Kimi 缩层仿真 | [!1207](https://gitcode.com/Ascend/msmodeling/merge_requests/1207) |
| 2 | 修复容量规划中 Prefill 回退 QPS 的分母。缺少 concurrency 的 Prefill 行改按 input_length 计算请求 QPS，避免副本数被低估。 | `throughput_optimizer` 容量规划 | [!1221](https://gitcode.com/Ascend/msmodeling/merge_requests/1221) |
| 3 | 修复 Kimi-K3 在非法 MLA TP 下直接崩溃的问题。非法候选会被跳过，并说明为什么没有可行解。 | Kimi-K3 容量规划与并行搜索 | [!1233](https://gitcode.com/Ascend/msmodeling/merge_requests/1233) |
| 4 | 修复本地模型目录无法命中模板图的问题，并把模板图激活显存计入结果。同步重建 GLM-5.3、DeepSeek-V4-Pro 和 Kimi-K3 模板。 | 模板图复用与显存结果 | [!1181](https://gitcode.com/Ascend/msmodeling/merge_requests/1181)、[!1131](https://gitcode.com/Ascend/msmodeling/merge_requests/1131) |
| 5 | 修复 DeepSeek V4 的 wo_b 量化对齐、仿真切片和 A3 实测查询回放。已采集的 V4 算子可以用于生产查询。 | DeepSeek V4 仿真与实测数据 | [!864](https://gitcode.com/Ascend/msmodeling/merge_requests/864)、[!1129](https://gitcode.com/Ascend/msmodeling/merge_requests/1129)、[!1130](https://gitcode.com/Ascend/msmodeling/merge_requests/1130) |
| 6 | 单个候选编译失败时跳过该候选，不再让整次吞吐搜索中断。 | `serving_cast` 多候选搜索 | [!1329](https://gitcode.com/Ascend/msmodeling/merge_requests/1329) |
| 7 | 修复 OptiX 将僵尸进程误判为仍在运行、以及 Agent 中断后无法继续的问题。清理后可以继续后续轮次。 | OptiX Agent 与 PD 分离寻优 | [!1259](https://gitcode.com/Ascend/msmodeling/merge_requests/1259) |
| 8 | 修复 PD 搜索把单轮候选数误当作累计预算、以及累计时间到期后无法停止已开始搜索的问题。 | OptiX PD 分离寻优 | [!1273](https://gitcode.com/Ascend/msmodeling/merge_requests/1273) |
| 9 | 修复重新采集上下文时静默丢掉 `search_space` 的问题。重采集后会保留搜索空间和约束表达式。 | OptiX Agent 上下文采集 | [!1275](https://gitcode.com/Ascend/msmodeling/merge_requests/1275) |

## 6. 已知问题

不涉及。

## 7. 致谢

感谢以下贡献者对本版本的贡献：

| 序号 | 贡献者 | 贡献内容 | 关联 PR |
| --- | --- | --- | --- |
| 1 | lutean | DeepSeek-V4.1-Flash 仿真 | [!890](https://gitcode.com/Ascend/msmodeling/merge_requests/890) |
| 2 | yuyinkai1 | Qwen3.8-Flash-Next 适配 | [!1032](https://gitcode.com/Ascend/msmodeling/merge_requests/1032) |
| 3 | mjsz11 | Step 5 Preview 适配，以及容量规划 Prefill QPS 回退修复 | [!1018](https://gitcode.com/Ascend/msmodeling/merge_requests/1018)、[!1221](https://gitcode.com/Ascend/msmodeling/merge_requests/1221) |
| 4 | hanxinlong1999 | KV Cache 卸载与 Bailing V3 VL | [!784](https://gitcode.com/Ascend/msmodeling/merge_requests/784)、[!1027](https://gitcode.com/Ascend/msmodeling/merge_requests/1027) |
| 5 | Hudingyi | 容量规划、Bailing V3 VL 服务化仿真，以及 Kimi-K3 非法 MLA TP 修复 | [!927](https://gitcode.com/Ascend/msmodeling/merge_requests/927)、[!1053](https://gitcode.com/Ascend/msmodeling/merge_requests/1053)、[!1233](https://gitcode.com/Ascend/msmodeling/merge_requests/1233) |
| 6 | weixin_43113933 | MiniMax M3.1 适配 | [!1126](https://gitcode.com/Ascend/msmodeling/merge_requests/1126) |
| 7 | hepeixian | HIF8 量化与 DeepSeek V4 实测数据 | [!1044](https://gitcode.com/Ascend/msmodeling/merge_requests/1044)、[!1070](https://gitcode.com/Ascend/msmodeling/merge_requests/1070)、[!1130](https://gitcode.com/Ascend/msmodeling/merge_requests/1130) |
| 8 | jhon-117 | 共享专家多流重叠 | [!1090](https://gitcode.com/Ascend/msmodeling/merge_requests/1090) |
| 9 | ChenHuiwen | 显存分项与峰值计算 | [!1097](https://gitcode.com/Ascend/msmodeling/merge_requests/1097) |
| 10 | Layabout__ | 无 NPU 模板图获取与复用 | [!1030](https://gitcode.com/Ascend/msmodeling/merge_requests/1030) |
| 11 | jia_ya_nan | Kimi-K3 模板图、模板身份匹配，以及移除 Gradio 依赖 | [!1118](https://gitcode.com/Ascend/msmodeling/merge_requests/1118)、[!1181](https://gitcode.com/Ascend/msmodeling/merge_requests/1181)、[!848](https://gitcode.com/Ascend/msmodeling/merge_requests/848) |
| 12 | zwt__ | Benchmark 模式、多 case 组合上限，以及单候选编译失败跳过 | [!1046](https://gitcode.com/Ascend/msmodeling/merge_requests/1046)、[!1260](https://gitcode.com/Ascend/msmodeling/merge_requests/1260)、[!1329](https://gitcode.com/Ascend/msmodeling/merge_requests/1329) |
| 13 | minghang_c | 吞吐寻优最大并发限制 | [!1017](https://gitcode.com/Ascend/msmodeling/merge_requests/1017) |
| 14 | zhenghaojie | 实测算子扩样 Skill | [!1115](https://gitcode.com/Ascend/msmodeling/merge_requests/1115) |
| 15 | wangshen001 | Kimi K3 实测算子接入与缩层缓存修复 | [!1120](https://gitcode.com/Ascend/msmodeling/merge_requests/1120)、[!1207](https://gitcode.com/Ascend/msmodeling/merge_requests/1207) |
| 16 | zhenyu_zhang | DeepSeek V4 wo_b 量化对齐 | [!864](https://gitcode.com/Ascend/msmodeling/merge_requests/864) |
| 17 | wendellX | 多机混部与多机 PD 分离 Agent 寻优 | [!998](https://gitcode.com/Ascend/msmodeling/merge_requests/998)、[!1037](https://gitcode.com/Ascend/msmodeling/merge_requests/1037) |
| 18 | tt0cool | PD 配比自动锁搜、AISBench Auto 与 PD 搜索预算修复 | [!1088](https://gitcode.com/Ascend/msmodeling/merge_requests/1088)、[!1152](https://gitcode.com/Ascend/msmodeling/merge_requests/1152)、[!1273](https://gitcode.com/Ascend/msmodeling/merge_requests/1273) |
| 19 | Gxiaoguai | Agent 并发扫描与 SLO 定档 | [!1077](https://gitcode.com/Ascend/msmodeling/merge_requests/1077) |
| 20 | hid10008085 | 重采集时保留 search_space | [!1275](https://gitcode.com/Ascend/msmodeling/merge_requests/1275) |
| 21 | Secluded_Ocean | 实测算子数据库整理与单算子 replay 补齐 | [!989](https://gitcode.com/Ascend/msmodeling/merge_requests/989)、[!1005](https://gitcode.com/Ascend/msmodeling/merge_requests/1005) |
| 22 | stormchasingg | Ling 模型权重校准，以及 M-RoPE 与 KDA 校准 | [!1064](https://gitcode.com/Ascend/msmodeling/merge_requests/1064)、[!1124](https://gitcode.com/Ascend/msmodeling/merge_requests/1124) |
| 23 | liu977803265 | PD 分离远程寻优环境变量与 ATB 运行环境 | [!1084](https://gitcode.com/Ascend/msmodeling/merge_requests/1084) |
