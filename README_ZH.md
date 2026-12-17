<div align="right">
  <a href="./README.md">English</a> | <b>简体中文</b>
</div>

<div align="center">

<p align="center"><a href="https://www.runninghub.cn"><img src="./docs/assets/runninghub_logo.png" alt="RunningHub" width="260" height="58" /></a></p>

<h1>RH-H3-Infinite</h1>

<p><b>专为 NVIDIA RTX 5090（PCIe Gen5 Switch 无 NVLink 拓扑）打造的全栈实时互动直播与单卡无限长视频加速平台</b></p>

<p><b>RH-H3 无限</b>（8× 5090 Switch 真 768p 实时直播 &nbsp;·&nbsp; 单卡离线无限长片与真 1080p 二阶段加速 &nbsp;·&nbsp; 9 图 + 3 视频多参导演 Agent）<br/><b>原生兼容加速：<code>SenseNova-Realita</code></b>（4× 5090 <code>25–26 fps</code> / 8× 5090 <code>33–35 fps</code> 真 768p 实时直播 &nbsp;·&nbsp; 单卡 <code>5s–60s</code> 离线高速生成）</p>

<p align="center"><a href="https://arxiv.org/abs/2612.24571"><img src="https://img.shields.io/badge/arXiv-2612.24571-b31b1b.svg" alt="arXiv:2612.24571" height="20" /></a>&nbsp;<a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" height="20" /></a>&nbsp;<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg" alt="Python 3.11+" height="20" /></a>&nbsp;<a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/RTX%205090-PCIe%20Gen5%20Switch-76B900.svg" alt="RTX 5090 PCIe Gen5 Switch" height="20" /></a>&nbsp;<a href="https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D-FFD21E.svg" alt="Hugging Face 模型权重" height="20" /></a>&nbsp;<a href="https://modelscope.cn/organization/RunningHubAI"><img src="https://img.shields.io/badge/ModelScope-%E6%A8%A1%E5%9E%8B%E5%BA%93-624AFF.svg" alt="ModelScope" height="20" /></a></p>

<p>
  <a href="https://arxiv.org/abs/2612.24571">技术论文 (arXiv)</a> ·
  <a href="#效果展示">效果展示</a> ·
  <a href="#最新动态与硬件选型矩阵">选型矩阵</a> ·
  <a href="#五大主体系统架构">系统架构</a> ·
  <a href="#模型库与双镜像下载">模型下载</a> ·
  <a href="#快速开始与运行方式">快速开始与运行</a> ·
  <a href="#实测基准数据">实测基准</a> ·
  <a href="./docs/api_reference.md">接口文档</a> ·
  <a href="#贡献者">贡献者</a>
</p>

</div>

---

## 核心突破一览（Why RH-H3-Infinite?）

以 `MiniMax-H3`（330 亿参数）为代表的**原生音画同源**基座大模型，能在同一次前向计算中原生生成人物微表情、呼吸光影、环境声效与中英双语精准口型，彻底跨代碾压传统“TTS 配音 + 嘴型贴皮”数字人。然而此前全行业落地均被困在**两堵高墙**之外：**15 秒短视频封印**（强行续写极易跳帧、周期闪烁、崩脸发灰、复读台词、底噪放大成电音）与**百万级 NVLink 超算 / 显存高墙**。

**《RH-H3 无限》（RH-H3-Infinite）** 在无 NVLink 的消费级 **NVIDIA RTX 5090** 体系上一次性打穿这两堵高墙——集成了 22 个自研底层 CUDA/Triton/CuTe 算子、4 步自强迫双向滑窗微调、单卡有界显存真 1080p 离线影视引擎、Agent 自主多镜头规划大脑，并**原生兼容加速开源流式模型 `SenseNova-Realita`**：

- **无 NVLink 跑通 330 亿满血双向模型 768p 端到端 `1:1` 实时直播**：在配备**双 PCIe Gen5 Switch** 的 `8× RTX 5090` 服务器上，自研 `NVFP4-RHT16` 融合旋转四比特算子（量化提速 **`4.69×`**、PSNR 较朴素四比特提升 **`+3.72 dB`**）配合掩码驱动 `TP4×CP2` 稀疏环形通信（跨 Switch 请求字节直砍 **`66.81%`**）与 `DeCo-FP8` 注意力补偿，实测**连续 10 分钟（`600.17 s`）`768×1344` 立体声成片端到端耗时仅 `596.1 s`（`RTF 0.966–0.993`）**，固定机位 `Y3` 连续 **`94+ 分钟`** 零漂移（`0/11` 跳帧、英文盲测词错率 **`0.00%` WER**）。
- **90 GiB+ 管线塞进单张消费卡：24 GiB 可跑离线 768p 无限长片，32 GiB 直出真 1080p**：自研 `Curve-AdaLN` 将 24.23 GiB 动态调制参数极限浓缩 **`335×`** 至 `74 MiB`（`0.25 s` 闪电换入）。固定单窗配置下连续离线生成 `5 s → 60 s+` 长片显存跨时长零累积增长（稳压在 **`20.5–21.6 GiB`**、主机内存 `< 100 MB`，主流 **24 GiB 显卡即可本地畅跑离线长片**）；`2+2 / 3+3` 二阶段潜空间超分让单卡 768p 去噪再提速 **`31%+`**（5 秒仅 **`27.3 s`**），单张 32 GiB 显卡更可直接原生产出 **`1056×1920` 真 1080p** 超清有声大片（峰值 `28.44 GiB`）。
- **原生兼容加速 `SenseNova-Realita`：显卡数量与硬件成本直接砍半**：将该开源因果流式模型无缝接入本引擎后，**仅需 `4× RTX 5090` 即可在全部 6 种驱动模式下稳跑 `25.1–26.3 fps` 真 768p 实时高清流（连续 884 块长流均值 `25.68 fps`，以一半显卡追平并反超官方 8 卡 `LightX2V` 基线）**；`8× RTX 5090` 双 Switch 下更狂飙至 **`32.8–35.0 fps`**（`< 610 ms` 热交互延迟），单卡离线生成 60 秒长片提速 **`2.06×`**。
- **内置 `MasterDirector` 自主导演 Agent 与 `9+3` 参考预算大脑**：一句话故事全自动拆解多镜头剧本、规划 `CUT / CONTINUE` 排窗并自动抓拍锁人锁声，在 56 条公开多镜头评测中将跨镜角色一致性（`SFace`）大幅拉升 **`+31.6%`** 并实现**跨窗台词零复读**；自适应 `9 图 + 3 视频 + 3 音频` 预算器在全满载下**将去噪耗时直接砍半（`-52.0%`，`79.6 s → 38.2 s`）** 并立省 **`5.33 GiB`** 显存。
- **`~12 GB` 通用单文件权重通吃 `1 / 4 / 8` 卡**：拓扑无关单 `.safetensors` 文件开箱即跑、零在线量化，推理期彻底告别 135 GB BF16 / INT8c / LoRA 繁琐下载，单卡冷加载提速 **`6.3–6.7×`**（仅 **`2.71 s`**）。

---

## 效果展示

> 本仓库遵循零大文件入库规范（`.git` 中不含任何二进制 MP4）。下方 2×2 HTML5 `<video>` 展示位已就绪，将在首个正式 Release 挂载 GitHub `user-attachments` 视频链接；完整高码率原片与 `2+2 / 3+3 / 4+4` 横向对比已同步至魔搭社区（ModelScope）与 Hugging Face。

<table>
  <tr>
    <td width="50%" align="center">
      <b>RH-H3 无限 — 红袍白虎雪林分镜（<code>h3-0525</code>）</b><br/>
      <sub>1× RTX 5090 · 768×1344 · 15s 无缝 <code>4+4</code> · <code>CUT → CONTINUE → CONTINUE</code> · 21.6 GiB 恒定显存</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_H3_WHITE_TIGER_4P4" width="100%" controls></video>
    </td>
    <td width="50%" align="center">
      <b>RH-H3 无限 — 2-Ref 跨切镜闭环与口播同步（<code>h3-0158</code> / <code>h3-0029</code>）</b><br/>
      <sub>1× RTX 5090 · 768p · 15s 二阶段（<code>4+4</code> 步）+ 多参考（<code>9 图 + 3 视频</code>）MasterDirector v4.1 · 6 案例接缝 0.42–1.74 ΔY（2-Ref 2.16 ΔY）</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_H3_CROSSCUT_2REF" width="100%" controls></video>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>RH-H3 无限 — 8 卡真 768p 实时互动直播间</b><br/>
      <sub>8× RTX 5090 PCIe Gen5 Switch（无需 NVLink）· 768×1344 · 稳态 <b>RTF 0.966</b> · OBS/RTMP/SRT</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_H3_8GPU_LIVE_768P" width="100%" controls></video>
    </td>
    <td width="50%" align="center">
      <b>兼容加速：SenseNova-Realita — 4 卡 / 8 卡 <code>25–35 fps</code> 真 768p 实时直播</b><br/>
      <sub>4× RTX 5090（<b>25.1–26.3 fps</b>）与 8× RTX 5090（<b>32.8–35.0 fps</b>）· 热交互延迟 577–758 ms</sub><br/>
      <video src="https://github.com/user-attachments/assets/PLACEHOLDER_REALITA_SM120_LIVE" width="100%" controls></video>
    </td>
  </tr>
</table>

> 完整高码率原片与多档消融对比：[ModelScope 魔搭社区画廊](https://modelscope.cn/datasets/RunningHubAI/RH-H3-Infinite-Demos) · [Hugging Face 演示集](https://huggingface.co/datasets/RunningHub-Official/RH-H3-Infinite-Demos)

---

## 最新动态与硬件选型矩阵

### 最新动态
- **[2026-12]** 36 页完整技术论文正式上线 arXiv：**[RH-H3 Infinite: Real-Time and Long-Horizon Audiovisual Generation with a 33B Diffusion Transformer](https://arxiv.org/abs/2612.24571)**（[PDF 直链](https://arxiv.org/pdf/2612.24571)）。
- **[2026-12]** 正式发布 **通用单文件 RTX 5090 NVFP4-RHT16 权重** 至 Hugging Face：**[RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights)**（`rh_h3_infinite_exp4c_g080_nvfp4.safetensors` `11.67 GiB` 与 `sensenova_realita_v1_nvfp4.safetensors` `11.91 GiB`）。每引擎仅需一个拓扑无关 `.safetensors` 单文件即可通过精确 `[N//128, K//64, 512]` 分块切片原生通吃 **`1 / 4 / 8` 卡**，**零在线量化**、推理期**彻底免去 INT8c / LoRA / 135 GB BF16**——H3 单卡冷启动提速 **`6.3–6.7×`**（`17–18.1 s → 2.71 s`），H3 4 卡启动缩短 **`26.3 s`**（`73.0 s → 46.7 s`），H3 8 卡常驻服务启动缩短 **`~40 s`**（`89.9 s → 49.7 s`），并配套上线 `rh-infinite quantize` 一键导出命令。
- **[2026-12]** 正式开源 **RH-H3-Infinite v1.0.0**（Apache-2.0）：统一 `rh_infinite` 单包 + **22 个全开源 RTX 5090 PCIe Switch 内核**（`NVFP4-RHT16`、CP2 稀疏 Ring DeCo-FP8、TP4/TP8 Qwen3-VL、Switch 感知 8 卡并行 VAE、OpenMP 时序去闪）、**RH-H3 无限**（8 卡 Switch 真 768p 实时直播 + 4/1 卡缓冲推流 + 单卡二阶段 `2+2/3+3/4+4` 步无缝长视频与真 1080p + `9 图 + 3 视频` MasterDirector v4.1）、**原生兼容加速 SenseNova-Realita（RTX 5090）**（`4 卡 25–26 fps` / `8 卡 33–35 fps` 真 768p 实时直播 + 单卡 `5s–60s` 高速输出）、统一常驻模型服务层（`/dev/shm` 零拷贝 IPC）与双语 Demo Web Studio。

### 硬件与模型选型矩阵（`RTX 5090 32 GiB`，双 PCIe Gen5 Switch — 无需 NVLink）

| 显卡配置 | **RH-H3 无限** *（无状态双向全窗）* | **兼容加速：SenseNova-Realita** *（因果分块流式，RTX 5090 加速）* |
| :--- | :--- | :--- |
| **`1× RTX 5090`** *（24–32 GiB）* | **离线无缝长视频（`2+2 / 3+3 / 4+4` + 真 1080p）**：5s 仅 **`26.3–27.3 s`**（`2+2`），15s 仅 **`87.0–89.5 s`**，恒定 **`20.5–21.6 GiB`** 显存（`ΔVRAM = 0`，原生兼容 24 GiB 消费卡，主机内存仅 `92.4 MB`）。<br/>**单卡直播**：定位为 **缓冲推流（Buffered Streaming）**（`RTF 4.56–7.45`，非 `< 1.0` 真实时，适用于单卡推流调试与离线播单）。 | **离线连续 `5s–60s` 高速输出（`1-Pass b4 + compact`）**：15s 仅 **`82.64 s`**，30s **`141.31 s`**，60s **`258.79 s`**（`768×1344`，60s 较 H3 单遍快 `2.06×`）；`544×960` 60s 仅 **`137.37 s`**（`10.40 fps` E2E）。显存恒定 **`28.96 GiB`**（`ΔVRAM = 0`，需 32 GiB 显卡）。 |
| **`4× RTX 5090`** *（单 Switch 直连）* | **单 Switch `TP4×CP1` 缓冲/准实时直播（`768×1344`）**：**`9.92 s/窗`**（`DiT 7.85 s`、`VAE 1.85 s`、**`RTF 2.33` / `10.3 fps`**），`24.84 GiB/卡`（零跨 Switch 通信，属非 `<1.0` 缓冲流）。 | **真 768p 实时直播（`TP4×CP1` @ `500 W`）**：**`25.07–26.25 fps`**（`RTF 0.914–0.957`），热交互 `TTFF_warm 729–758 ms`，全栈同驻 `≤ 21.0 GiB/卡`——**以一半显卡成本追平并反超官方 8 卡 `LightX2V`！** |
| **`8× RTX 5090`** *（双 Switch 节点）* | **真 768p 实时互动直播（`TP4×CP2` + CP2 稀疏）**：**`RTF 0.966`**（`768×1344`），`CER 0.000`，`94+ 分钟` `Y3` 零漂移长跑（`0/11` 跳切，`0.968` 背景 SSIM），常驻服务 `0.5 s` 热连 + `4 s` 单镜重摇。 | **高裕度真 768p 实时互动直播（`TP4×CP2` + Switch 感知 8 卡 VAE）**：**`32.83–34.95 fps`**（`RTF 0.687–0.731`），热交互 `TTFF_warm 577–608 ms`，**9 图多参考仍稳 `32.62 fps`**，无压缩 `5fwd+Dense` 仍达 `25.65 fps`。 |

**选型建议**：
- 选 **RH-H3 无限**：一句话多镜头叙事影视（`MasterDirector v4.1`）、完整 **`9+3` 12 槽全模态多参考**（`21.76 GiB`）、**真 1080p 直出（`1056×1920`）**、**24 GiB 单卡兼容**，或 8 卡双向全窗 768p 直播。
- 选 **本引擎兼容加速的 SenseNova-Realita（RTX 5090）**：**4 卡高性价比真 768p 实时直播（`25–26 fps`）**、**8 卡 `33–35 fps` 超低 `< 610 ms` 热交互直播**，或单卡 `15s–60s` 高速口播生成。

---

## 五大主体系统架构

仓库严格按照 **五大主体、零环依赖** 组织（`kernels/` 为纯叶节点，对 `rh_infinite/` 零反向导入），并面向 **`1× / 4× / 8× NVIDIA RTX 5090（32 GiB）` + 双 PCIe Gen5 Switch 无 NVLink 拓扑** 深度协同设计（Switch 内 `TP4` PIX 直连 P2P + 跨 Switch 低频 `CP2` 与 Switch 感知 8 卡异步 VAE——**并非通用 SM120 / Blackwell 全系列兼容方案**）：

<p align="center"><img src="./docs/assets/architecture_zh.png" alt="RH-H3-Infinite 五大主体架构（面向 RTX 5090 PCIe Gen5 Switch）" width="100%" /></p>

深度架构文档：[docs/architecture.md](./docs/architecture.md) · [kernels/README.md](./kernels/README.md)

---

## 模型库与双镜像下载

底座模型权重 **不包含** 在本仓库中，须按各自上游模型协议单独下载（详见 [许可协议与第三方声明](#许可协议与第三方声明)）。下表环境变量与默认路径与 [`.env.example`](./.env.example) **严格 1:1 对齐**，国内用户推荐优先使用 **ModelScope 魔搭社区** 镜像。

> **官方 Hugging Face 权重仓库**：**[https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights)**
>
> **通用单文件 NVFP4 极简部署（双引擎总磁盘仅 ~85 GB！）**：仅需从上方仓库下载**两个通用单文件 NVFP4 权重**（`11.67 GiB` + `11.91 GiB`），并直接复用官方上游 **MiniMax-H3** 共享 VAE/Qwen3-VL 底座与 **LBH-2D** 上采样器即可同时运行两套引擎。单个 `.safetensors` 文件原生通吃 **`1 / 4 / 8` 张 RTX 5090** 且零在线量化——**推理阶段完全不需要下载 20 GB INT8c、1.4 GB LoRA、旧版 6 文件 TP4 分片或 135 GB Realita BF16 权重！**

| 权重组件 | 作用、精度与实测体积 | `.env.example` 变量与默认路径 | Hugging Face（已上线） | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **★ RH-H3 无限单文件 NVFP4** | **通用 `1/4/8` 卡 NVFP4-RHT16**（已融合 `exp4c_g080` LoRA，`932` 张量，**`11.67 GiB`** / `12.53 GB`，SHA-256 `26f50280…`） | `H3_NVFP4_PATH`<br/>`./models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors` | [RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights)（[单文件直链](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights/blob/main/rh_h3_infinite_exp4c_g080_nvfp4.safetensors)） | *即将同步镜像* |
| **★ SenseNova-Realita 单文件 NVFP4** | **通用 `1/4/8` 卡 NVFP4-RHT16**（内置 `config.json` 与 `adaln_b4`/`std`，`844` 张量，**`11.91 GiB`** / `12.79 GB`，SHA-256 `fd7891f5…`） | `REALITA_NVFP4_PATH`<br/>`./models/sensenova_realita_v1_nvfp4.safetensors` | [RunningHub-Official/RH-H3-Infinite-Weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights)（[单文件直链](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights/blob/main/sensenova_realita_v1_nvfp4.safetensors)） | *即将同步镜像* |
| **MiniMax-H3 共享底座** *（复用官方上游）* | 双引擎共享 `vae/`、`audio_vae/`、`text_encoder/`（Qwen3-VL-32B）、`tokenizer/`、`processor/`（`download --target h3` 自动跳过 60+ GB BF16 DiT） | `H3_MODEL_DIR`<br/>`./models/MiniMax-H3` | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | [MiniMaxAI/MiniMax-H3](https://modelscope.cn/models/MiniMaxAI/MiniMax-H3) |
| **LBH-2D 潜空间上采样器** *（复用官方上游）* | 纯 PyTorch 2D 上采样权重（`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`），用于无缝 `2+2 / 3+3 / 4+4` 与真 1080p | `H3_UPSCALER_PATH`<br/>`./models/lbh_upscaler_2d.safetensors` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://modelscope.cn/models/LBH-123-AI/Minimax_h3_latent_Upscaler) |
| **Realita Qwen3-VL PP4 NVFP4** *（可选）* | 预量化 4 卡 Qwen3-VL 编码器，用于超低延迟 Realita 直播（留空则自动回退 `H3_MODEL_DIR/text_encoder`） | `REALITA_QWEN_NVFP4_DIR`<br/>*（可选）* | 运行 `python -m rh_infinite.realita.core.quantize qwen-pp4` 生成 | 运行 `python -m rh_infinite.realita.core.quantize qwen-pp4` 生成 |
| **入门主播素材** | 仓库已内置 Chloe EN 与小满 ZH 入门素材（[`examples/assets/`](./examples/assets/)，总计 `< 1 MB`，开箱即跑） | `examples/assets/` *（已内置）* | 已随代码仓内置 | 已随代码仓内置 |
| *仅自导出用上游 BF16* *（可选）* | `REALITA_MODEL_DIR`（`sensenova/SenseNova-Realita-V1.0`）——**推理无需配置**；仅自导出 `rh-infinite quantize` 时按需下载 | `.env` 留空即可 | [sensenova/SenseNova-Realita-V1.0](https://huggingface.co/sensenova/SenseNova-Realita-V1.0) | [SenseNova-Realita-V1.0](https://modelscope.cn/models/SenseTime/SenseNova-Realita-V1.0) |

<details>
<summary><b>Hugging Face / ModelScope 下载命令与 <code>rh-infinite quantize</code> 单文件自导出命令</b></summary>

```bash
# 推荐：从 Hugging Face 下载两个通用单文件 NVFP4 权重，共享 MiniMax-H3 VAE/Qwen 与 LBH-2D 支持魔搭镜像
rh-infinite download --target h3-fp4 --source hf
rh-infinite download --target realita-fp4 --source hf
rh-infinite download --target h3 --source modelscope
rh-infinite download --target upscaler --source modelscope

# 或直接使用 Hugging Face CLI 拉取单文件权重（https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights）：
hf download RunningHub-Official/RH-H3-Infinite-Weights \
  rh_h3_infinite_exp4c_g080_nvfp4.safetensors \
  sensenova_realita_v1_nvfp4.safetensors \
  --local-dir ./models

# 可选：下载全部 7 位内置主播高清图与音色包（Chloe 与小满已随仓库内置）
rh-infinite download --target assets --source hf

# 可选：由原始权重自行复现导出两个通用单文件 NVFP4 权重
rh-infinite quantize --engine h3 \
  --int8c-path ./models/MiniMax-H3-INT8c \
  --lora-dir ./checkpoints/release_v1 \
  --model-root ./models/MiniMax-H3 \
  --output ./models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors

rh-infinite quantize --engine realita \
  --bf16-dir ./models/SenseNova-Realita/transformer_realita \
  --output ./models/sensenova_realita_v1_nvfp4.safetensors
```
</details>

---

## 快速开始与运行方式

### 环境要求
- **硬件口径说明（专为 RTX 5090 + PCIe Gen5 Switch 定制，非通用 SM120）**：本仓库所有 CUDA 算子、P2P 通信网格与显存编排专为 **`1× NVIDIA RTX 5090`（32 GiB）** 单卡与 **`4×` / `8× RTX 5090` PCIe Gen5 Switch 无 NVLink 服务器**（须关闭 PCIe ACS 保证 Switch 内 `PIX` 直连，详见 [docs/h3_live_and_cinema.md](./docs/h3_live_and_cinema.md)）深度定制与实测；**不承诺对其他 SM120 / Blackwell 型号或非 Switch 拓扑通用兼容**。
- **软件**：Linux x86_64、**CUDA Toolkit 13.0+**（针对 RTX 5090 使用 `nvcc -arch=sm_120` 编译）、Python **3.11+**、`g++`（C++17 + OpenMP）与 `ffmpeg`（支持 `h264_nvenc`、`aac`、`flv`、`mpegts`）。

### 1. 安装、编译内核与下载单文件权重（一次性准备）

```bash
# 第 1 步：克隆仓库，按序安装 PyTorch (+cu130)、锁定版 diffusers 与本包
git clone https://github.com/RH-RunningHub/RH-H3-Infinite.git
cd RH-H3-Infinite
pip install "torch>=2.10.0" "torchvision" --index-url https://download.pytorch.org/whl/cu130
pip install "diffusers==0.42.0"
pip install -e ".[blackwell,realita]"
cp .env.example .env

# 第 2 步：一次性编译全部 22 个 RTX 5090 内核（约 10 秒，全动态几何——换分辨率/主播永不重编！）
CUDA_HOME=/usr/local/cuda-13.0 CUDA_ARCH=sm_120 make kernels

# 第 3 步：下载通用单文件 NVFP4 权重（HF 已上线）+ 共享 VAE/Qwen 与 LBH-2D（支持魔搭镜像）
rh-infinite download --target h3-fp4 --source hf
rh-infinite download --target realita-fp4 --source hf
rh-infinite download --target h3 --source modelscope
rh-infinite download --target upscaler --source modelscope

# 第 4 步：一键体检（检查 GPU、22 个 .so 内核与单文件权重）
rh-infinite doctor --strict
```

### 2. 按卡数与场景一键速查

| 显卡配置 | 目标场景 | 启动命令 |
| :---: | :--- | :--- |
| **`1× 5090`** | **H3 单卡无缝冒烟** *（零 API Key，`2+2`）* | `CUDA_VISIBLE_DEVICES=0 rh-infinite cinema --backend 1gpu --tier 2+2 --storyboard examples/prompts/cinema_tiger.json --no-vlm-guard` |
| **`1× 5090`** | **H3 一句话导演影视** *（`2+2 / 3+3 / 4+4`）* | `CUDA_VISIBLE_DEVICES=0 rh-infinite cinema --backend 1gpu --tier 4+4 --prompt "你的故事..." --duration 15 --aspect 768p_9x16` |
| **`1× 5090`** | **SenseNova-Realita `5s–60s` 输出** *（一行速跑）* | `CUDA_VISIBLE_DEVICES=0 rh-infinite generate --engine realita --duration 15 --res 768x1344` |
| **`4× 5090`** | **SenseNova-Realita 4 卡真 768p 直播** *（`25–26 fps`）* | `CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live --engine realita --gpus 4 --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt` |
| **`8× 5090`** | **SenseNova-Realita 8 卡高帧直播** *（`33–35 fps`）* | `rh-infinite live --engine realita --gpus 8 --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt` |
| **`8× 5090`** | **H3 8 卡真 768p 直播** *（`RTF 0.966`，解耦常驻）* | 终端 1：`rh-infinite serve --engine h3 --gpus 8` · 终端 2：`rh-infinite live --engine h3 --gpus 8` |
| **任意配置** | **双语 Demo Web Studio** *（`:8000` 可视化台）* | `rh-infinite web --host 0.0.0.0 --port 8000` *（自动对接 `./outputs/live_studio` 实时流）* |

---

### 3. 分场景详细运行指南

#### A. RH-H3 无限 — 单卡长视频与影视输出（`1× RTX 5090`：`2+2 / 3+3 / 4+4` 与 `5s–60s`）

```bash
# 1. 零 API Key 极速冒烟（直接运行仓库内置分镜 JSON，单文件冷加载 ~2.7s，峰值显存 <24 GiB）
CUDA_VISIBLE_DEVICES=0 rh-infinite cinema \
  --backend 1gpu --tier 2+2 \
  --storyboard examples/prompts/cinema_tiger.json --no-vlm-guard \
  --out-dir ./outputs/tiger_smoke

# 2. 一句话自动分镜影视（在 `.env` 配置 H3_LLM_API_KEY；支持 --tier 2+2 | 3+3 | 4+4）
CUDA_VISIBLE_DEVICES=0 rh-infinite cinema \
  --backend 1gpu --tier 4+4 \
  --prompt "红袍旅人独行雪林竹海，身旁一头白虎缓步同行，镜头环绕推近" \
  --duration 15 --aspect 768p_9x16 --lang zh \
  --out-dir ./outputs/my_cinema

# 3. 单卡 1-Pass 连续直出（5s / 15s / 30s / 60s，显存恒定 21.6 GiB）
CUDA_VISIBLE_DEVICES=0 rh-infinite generate \
  --engine h3 --duration 15 --res 768x1344 \
  --ref-image examples/assets/xiaoman_beach_9x16.jpg \
  --ref-audio examples/assets/xiaoman_zh.wav \
  --prompt "阳光明媚的海边沙滩上，女生对着镜头自然微笑并轻松聊天" \
  --out ./outputs/h3_15s.mp4
```

#### B. RH-H3 无限 — 互动直播与推流（8 卡真 768p 实时直播 / 4 卡与 1 卡缓冲推流）

- **8 卡真 768p 实时直播（`RTF 0.966`，推荐解耦常驻模式）**：模型权重在终端 1 常驻显存，直播 / 网页 / 影视客户端 `0.5 秒` 秒连切换、无需重复加载：

```bash
# 终端 1 — 启动 8 卡常驻模型服务（单文件权重仅需 ~49.7 秒就绪）
rh-infinite serve --engine h3 --gpus 8 --port 7870

# 终端 2 — 启动直播推流驱动（0.5 秒热连终端 1）
rh-infinite live --engine h3 --gpus 8 --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt

# 终端 3 — 打开双语 Demo Web Studio -> 浏览器访问 http://localhost:8000
rh-infinite web --engine h3 --gpus 8 --host 0.0.0.0 --port 8000
```

> 如需单进程直接开播（不启 `serve`），直接加 `--direct`：`rh-infinite live --engine h3 --gpus 8 --direct --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt`。

- **4 卡单 Switch（`TP4×CP1`）与 1 卡缓冲推流** *（单命令进程内直跑，无需额外 `serve`）*：

```bash
# 4 卡单 Switch 缓冲/准实时直播（GPUs 0-3，768×1344 RTF 2.33）
CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live --engine h3 --gpus 4 \
  --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt

# 1 卡缓冲推流模式（24–32 GiB 单卡可用，适合推流调试与离线播单）
CUDA_VISIBLE_DEVICES=0 rh-infinite live --engine h3 --gpus 1 \
  --host-id xiaoman_beach_9x16 --profile 640p_9x16_rt
```

#### C. 兼容加速生态模型：SenseNova-Realita（RTX 5090） — 真 768p 实时直播（`4 / 8` 卡）与单卡输出（`1× 5090`）

> `rh-infinite live --engine realita` 直接在目标显卡拉起 `RealitaLiveDriver`——**一条命令开播，无需另起 `serve`**（请勿在同一批显卡上同时运行 `serve --engine realita` 与 `live --engine realita`）。

```bash
# 1. 4 卡真 768p 实时直播（500 W 下 25.1–26.3 fps，一半硬件成本反超官方 8 卡！）
CUDA_VISIBLE_DEVICES=0,1,2,3 rh-infinite live --engine realita --gpus 4 \
  --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt --task-mode RefA2VA

# 2. 8 卡高裕度实时直播（32.8–35.0 fps + Switch 感知 8 卡并行 VAE）
rh-infinite live --engine realita --gpus 8 \
  --host-id xiaoman_beach_9x16 --profile 768p_9x16_rt --task-mode RefA2VA

# 可选终端 2（配合 4 卡或 8 卡 Realita 直播）：打开 Web 控制台 -> http://localhost:8000
rh-infinite web --engine realita --gpus 4 --host 0.0.0.0 --port 8000

# 3. 单卡连续输出（5s / 15s / 30s / 60s，完全免去 135 GB BF16！）
#    极简一行试跑（自动读取内置 examples/prompts/realita_demo.json）：
CUDA_VISIBLE_DEVICES=0 rh-infinite generate --engine realita --duration 15 --res 768x1344
#    自定义参考图 + 参考音色 + 提示词（--mode 支持 ref2va | refa2v | refa2va）：
CUDA_VISIBLE_DEVICES=0 rh-infinite generate \
  --engine realita --duration 15 --res 768x1344 --mode refa2va \
  --ref-image examples/assets/xiaoman_beach_9x16.jpg \
  --ref-audio examples/assets/xiaoman_zh.wav \
  --prompt "阳光明媚的海边沙滩上，女生对着镜头自然微笑并轻松聊天" \
  --out ./outputs/realita_15s.mp4
```

#### D. 统一双语 Demo Web Studio 与独立 `/v1/*` 模型服务

- **Demo Web Studio（`rh-infinite web --host 0.0.0.0 --port 8000`）**：浏览器打开 `http://<服务器IP>:8000` 即可一站式切换中英文、切换 `RH-H3 无限 ⇄ SenseNova-Realita` 引擎，并操作直播间、一句话影视与 Realita 单卡任务；默认自动对接 `rh-infinite live` 的 `./outputs/live_studio` 实时流（零额外参数），同时支持 OBS/VLC 拉流（`http://<服务器IP>:8000/api/v1/stream.mp4`）与热插拔 RTMP/SRT/HLS 推流。
- **独立常驻模型服务（`rh-infinite serve --engine h3|realita --gpus 8|4|1 --port 7870`）**：对外暴露 `/v1/*` HTTP 与 POSIX `/dev/shm` 零拷贝 IPC 接口供业务管线集成，详见 [`docs/api_reference.md`](./docs/api_reference.md)。

---

## 实测基准数据

以下全部数据均在 **NVIDIA RTX 5090（32 GiB，`sm_120`，双 PCIe Gen5 Switch 无 NVLink，CUDA 13.0）** 上实机测量，零外推、零虚构。完整 Suite 1–8 消融数据与复现命令见 [`docs/benchmarks.md`](./docs/benchmarks.md)。

### 1. 多卡真 768p 实时互动直播对比（8 卡 / 4 卡）

| 引擎与并行配置 | 显卡 (功耗) | 分辨率与模式 | DiT | VAE | 稳态吞吐 / RTF | 热交互 `TTFF_warm` / 稳定性 | 峰值显存 / 卡 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| 官方 `LightX2V` *（文献基线）* | `8× 5090` | `768p` (`Ref2VA/A2V/A2VA`) | — | — | `24.78–25.34 fps` (`0.95–0.97`) | — | — |
| **SenseNova-Realita（RTX 5090）（`TP4×CP2`）** | **`8× 5090` (`500 W`)** | **`768×1344` (`Ref2VA/A2V/A2VA`)** | `419.8–420.3 ms` | `66.5–97.5 ms` | **`32.83–34.95 fps` (`0.687–0.731`)** | **`577–608 ms`** · 9 图稳 `32.62 fps` | `15.69–18.16 GiB` |
| **SenseNova-Realita（RTX 5090）（`TP4×CP1`）** | **`4× 5090` (`500 W`)** | **`768×1344` (`Ref2VA/A2V/A2VA`)** | `517.1–524.3 ms` | `130.5–153.8 ms` | **`25.07–26.25 fps` (`0.914–0.957`)** | **`729–758 ms`** *（半成本反超官方 8 卡！）* | `15.61 GiB` *（全栈 `21.00`）* |
| **RH-H3 无限（`TP4×CP2` 稀疏）** | **`8× 5090` (`500 W`)** | **`768×1344`**（4-NFE 全双向） | `3.056 s/窗` | `1.027 s/窗` | **`4.138 s/窗` (`RTF 0.966`)** | `7.74 s` 弹幕上屏 · **`CER 0.000`** | `25.87 GiB` |
| **RH-H3 无限（`TP4×CP2` Y3 稠密）** | **`8× 5090` (`500 W`)** | **`768×1024`**（3:4 竖屏） | `3.354 s/窗` | `0.762 s/窗` | **`4.116 s/窗` (`RTF 0.969`)** | **`0/11` 跳切**、`0.968` 背景 SSIM、`94+ min` | `16.98 GiB` |
| RH-H3 无限（`TP4×CP1`） | `4× 5090` | `768×1344`（单 Switch） | `7.85 s/窗` | `1.85 s/窗` | `9.92 s/窗` (`RTF 2.33` · `10.3 fps`) | 缓冲 / 准实时（`Qwen 0.11 s`） | `24.84 GiB` |

### 2. 单卡（`1× RTX 5090 @ 450 W`）双采样（`2+2 / 3+3 / 4+4` + 真 1080p）与 `5s–60s` 连续生成

| 引擎与模式 | 分辨率 | 目标时长 | DiT（+上采样） | VAE | **总 E2E 耗时** | DiT 峰值显存（`ΔVRAM`） | 关键指标 / 特性 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **RH-H3 无限 `2+2`**（`LBH-2D`） | `768×1344` | `5 s`（`119f`） | `21.20 s` | `6.07 s` | **`27.27 s`**（DiT `-31.3%`） | **`20.76 GiB`** | `SFace 0.8762` · **`CER 0.0000`** |
| **RH-H3 无限 `3+3`**（`LBH-2D`） | `768×1344` | `5 s`（`119f`） | `31.87 s` | `6.08 s` | **`37.95 s`**（较 6 步 `-32.2%`） | **`20.76 GiB`** | `SFace 0.8668` · `Lap 41.1` · **`CER 0.0000`** |
| **RH-H3 无限 `4+4`**（`Fix A+B`，6 案例） | `768×1344` / `1344×768` | `15 s`（`3×5 s`） | `119.9–142.4 s` | `18.5–19.0 s` | **`138.8–161.4 s`** | **`20.5–21.6 GiB`** | 接缝最大 **`0.42–1.74 ΔY`** · `DoG 1.53–3.04` · `0` 闪烁 |
| **RH-H3 无限 `2+2` + 导演 Agent** | `768p`（8 案例） | `15 s`（`360f`） | `68.0 s` | `18.8 s` | **`87.0 s`** *（含 `0.25 s` 换页）* | **`21.38 GiB`** | `SFace 0.382`（峰值 `0.659`）· **`WER 0.0000`** |
| **RH-H3 无限 `3+3` 真 1080p 直出** | **`1056×1920`** | `5 s`（`119f`） | `88.06 s` | `28.20 s` | **`116.26 s`**（较 6 步 `-35.3%`） | **`28.44 GiB`** | 原生 1080p 直出不缩回 · `CER 0.0000` |
| **RH-H3 无限 `1-Pass` 连续生成** | `768×1344` | `5 / 15 / 30 / 60 s` | `30.6 → 459.5 s` | `6.1 → 74.4 s` | `36.9 / 127.0 / 263.7 / 534.2 s` | **`21.60 GiB`（`Δ=0`）** | 原生兼容 24 GiB 卡 · 主机内存仅 **`92.4 MB`** |
| **SenseNova-Realita（RTX 5090） `1-Pass`** | `768×1344` | `5 / 15 / 30 / 60 s` | `39.7 → 212.5 s` | `3.8 → 46.0 s` | `43.8 /` **`82.6 / 141.3 / 258.8 s`** | `28.96 GiB`（`Δ=0`） | **60s 快 `2.06×`**（主机内存 `16.47 GiB`） |
| **SenseNova-Realita（RTX 5090） `1-Pass`** | `544×960` | `5 / 15 / 30 / 60 s` | `19.3 → 99.7 s` | `3.1 → 37.5 s` | `22.6 / 43.3 / 74.5 /` **`137.4 s`** | `28.77 GiB`（`Δ=0`） | **`10.40 fps` E2E**（2.29 分钟出 60 秒！） |

### 3. 通用单文件 NVFP4-RHT16 冷启动加速与严格隔离验证

在全新隔离环境中**仅配置**两个单文件 NVFP4 权重（`rh_h3_infinite_exp4c_g080_nvfp4.safetensors` `11.67 GiB` 与 `sensenova_realita_v1_nvfp4.safetensors` `11.91 GiB`）+ 共享 `H3_MODEL_DIR` VAE/Qwen + `H3_UPSCALER_PATH`（**零** INT8c、零 LoRA、零 135 GB BF16、零旧版 6 文件分片）实机验证结果：

| 引擎与隔离模式 | 显卡配置 | 单文件 DiT 加载 | 完整启动（对比旧版） | 稳态推理表现 | 峰值显存 / 卡 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **RH-H3 无限 `2+2` 影视**（`768×1344`） | `1× 5090` | **`2.71 s`** *（常驻 `12.20 GiB`）* | **`6.3–6.7×` 提速** *（旧 `17–18.1 s`）* | DiT `31.71 s`（`LBH-2D 464 ms`），VAE `9.29 s` | **`20.12 GiB`**（`< 24 GiB`） |
| **RH-H3 无限 `TP4×CP1` 直播**（`768×1344`） | `4× 5090` | **`2.92 s`**（`0.79 s + 2.13 s`） | **`46.7 s`** *（旧 `73.0 s`，**`-26.3 s`**）* | DiT `7.85 s`，VAE `1.86 s`，E2E `9.94 s`（`RTF 2.34`） | `23.73 GiB` |
| **RH-H3 无限 `serve`（`TP4×CP2`）**（`768×1344`） | `8× 5090` | **`5.44 s`**（`0.81 s + 4.63 s`） | **`49.7 s`** *（旧 `89.9 s`，**`1.8×` 提速**）* | W1 `/dev/shm` IPC `36 ms`，DiT `3.07 s` | `15.45–17.20 GiB` |
| **SenseNova-Realita `1-GPU`**（`544×960` 5 s） | `1× 5090` | **`2.38 s`** *（常驻 `10.16 GiB`）* | 零 135 GB BF16 *（Qwen 回退 `0.94 s`）* | DiT `31.20 s`，VAE `11.35 s`，E2E `42.98 s` | `28.85 GiB` |
| **SenseNova-Realita `TP4×CP1` 直播**（`640×1152`） | `4× 5090` | **`2.94 s`**（`4.9 GiB/卡`） | **`41.65 s`** 全栈就绪 | DiT `420.5 ms`，VAE `131.0 ms`，**`30.82 fps`**（`RTF 0.753`） | `18.04–19.87 GiB` |
| **SenseNova-Realita `TP4×CP2` 直播**（`768×1344`） | `8× 5090` | **`4.38 s`**（`4.9 GiB/卡`） | **`55.06 s`** 全栈就绪 | Switch 感知 8 卡 VAE `79.6–108.4 ms`，**`24.69 fps`**（峰 `27.6`） | `17.64–23.14 GiB` |

---

## 仓库结构与深度文档

```text
RH-H3-Infinite/
├── .github/                  # CI 门禁（ruff + 纯 CPU pytest + 0-SKIP 脱敏检查）、Issue/PR 模板与安全策略
├── kernels/                  # 主体 1：22 个 RTX 5090 CUDA/Triton/CuTe-DSL/OpenMP 内核（零反向导入）
├── third_party/              # 内置 NVIDIA TensorRT-LLM deco_attention（附官方 Apache-2.0 LICENSE）
├── rh_infinite/              # 唯一顶层 Python 包（统一 CLI：`rh-infinite`）
│   ├── common/               #   env_loader、kernel_loader、3 级配置、物理护栏、多路视频接出
│   ├── serve/                #   主体 2：统一常驻模型服务、/dev/shm IPC、HandleStore、协作租约与适配器
│   ├── h3_infinite/          #   主体 3：H3 核心、8 卡实时直播（4/1 卡缓冲推流）、单卡二阶段 + LBH-2D、MasterDirector v4.1
│   ├── realita/              #   主体 4：兼容加速 Realita 核心、Switch 感知 4/8 卡 VAE、量化器、8/4 卡直播与单卡输出
│   ├── agent/                #   双引擎共享中英双语直播智能体（LiveEvolutionBrain / RealitaAgent）
│   └── demo_web/             #   主体 5：零外部 CDN 双语 FastAPI + SPA 控制台（直播 + 影视 + Realita）
├── configs/                  # 默认脱敏配置、各引擎配置、5 档画幅配置与 7 套轻量主播 YAML
├── skills/                   # MiniMax-H3 官方规则与 8 套影视风格技能
├── examples/                 # 精简入门素材（总计 < 1 MB）与零 API Key 冒烟分镜 JSON
├── docs/                     # 5 篇深度技术指南（见下方链接）
└── tests/                    # 纯 CPU CI 单测 + 0-SKIP 开源脱敏与依赖环门禁
```

- [五大主体系统架构与双引擎帕累托边界](./docs/architecture.md)
- [RH-H3 无限指南：8 卡实时直播（4/1 卡缓冲推流）、PCIe ACS 调优与单卡影视](./docs/h3_live_and_cinema.md)
- [兼容加速 SenseNova-Realita（RTX 5090）指南：8/4 卡实时直播、单卡 5s–60s 与 NVFP4 量化](./docs/realita_sm120.md)
- [双引擎全量可复现消融数据（Suite 1–8）](./docs/benchmarks.md)
- [统一模型服务（`/v1/*`）与 Demo Web Studio（`/api/v1/*`）接口规范](./docs/api_reference.md)

---

## 路线图

- [x] **v1.0.0**：统一五大主体包（`rh_infinite`）、22 个开源 RTX 5090 内核（`NVFP4-RHT16`、CP2 稀疏 DeCo-FP8、Switch 感知 8 卡 VAE、OpenMP 去闪）、RH-H3 无限（8 卡 Switch 真 768p 实时直播 + 4/1 卡缓冲推流 + 单卡二阶段 `2+2/3+3/4+4` 步无缝长片与真 1080p + `9 图 + 3 视频` MasterDirector v4.1）、原生兼容加速 SenseNova-Realita（`4/8 卡` `25–35 fps` 实时直播 + 单卡 `5s–60s`）、统一常驻模型服务与双语 Demo Web Studio。
- [ ] 发布 Linux `sm_120` 预编译 Wheel（`pip install rh-h3-infinite`）与官方 CUDA 13.0 Docker 镜像。
- [ ] 在 8 卡常驻模型服务（`--backend serve`）上原生支持 `2+2 / 3+3 / 4+4` + `LBH-2D` 双采样。
- [ ] Realita 智能体 `<d>[Language] ...</d>` 语音标签直透与多卡分镜编排。
- [ ] ComfyUI 自定义节点与原生 Diffusers 管线集成。

---

## 贡献者

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/None9527">
        <img src="https://github.com/None9527.png?size=96" width="56" height="56" alt="@None9527" /><br/>
        <sub><b>@None9527</b></sub>
      </a>
    </td>
  </tr>
</table>

---

## 引用

技术论文：**[arXiv:2612.24571](https://arxiv.org/abs/2612.24571)**（[PDF](https://arxiv.org/pdf/2612.24571)）

若本项目或 RTX 5090 PCIe Switch 内核套件对您的研究或工程落地有所帮助，欢迎引用：

```bibtex
@article{li2026rhh3infinite,
  title         = {RH-H3 Infinite: Real-Time and Long-Horizon Audiovisual Generation with a 33B Diffusion Transformer},
  author        = {Li, Haonan and Guo, Linxin and Liang, Hongyuan and Ren, Haojie and Tang, Yu and Tao, Simeng and Wen, Jian and Yang, Hao and Yang, Xiaoya and Yu, Dehai and Yu, Huajian and Zhang, Yihan and Zhang, Zhu and Zhou, Liangjie},
  journal       = {arXiv preprint arXiv:2612.24571},
  year          = {2026},
  eprint        = {2612.24571},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2612.24571}
}
```

---

## 许可协议与第三方声明

- **本仓库源码与全部自研 RTX 5090 内核（`rh_infinite/`、`kernels/`、`configs/`、`examples/`、`docs/`）**：采用 **[Apache License 2.0](./LICENSE)** 开源。
- **内置 NVIDIA TensorRT-LLM `deco_attention`**：位于 `third_party/deco_attention/`，遵循 **[Apache License 2.0](./third_party/deco_attention/LICENSE)**（版权归 NVIDIA Corporation &amp; Affiliates 所有）。
- **上游底座模型权重（独立协议）**：本仓库**不分发** **MiniMax-H3** 与 **SenseNova-Realita V1.0** 等任何模型权重，请按需从官方渠道下载并遵守各自上游模型许可协议。

完整开源组件清单与归属声明见 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。
