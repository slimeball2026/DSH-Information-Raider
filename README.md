# 信息掠夺者 · Information Raider
本插件由slimeball与Deepseek v4.1flash和GPT 6.2sol共同开发。
## 上游仓库
- https://github.com/SAOS-3624/dsh-video-storyboard
- https://github.com/Sacredbluedragon/dsh-bili-watch
- https://github.com/PaddlePaddle/PaddleOCR
## 基本信息

信息掠夺者是 DeepSeek Harness（DSH）的聚合型 Host 插件。它把dsh-video-storyboard，dsh-bili-watch和PP-OCR-v6聚合在一个插件内，使AGENT能够把视频教程、录屏、字幕、截图和配套资料整理成可跟做的操作指南、学习笔记、查阅文档或选型材料。你可以告诉它读者是谁、要完成什么，以及哪些步骤需要截图或时间码。

## 0.2.0 版本更新

新增本地音频和视频的外部语音转写。用户要求转写，或已有字幕无法覆盖所需口述时，Agent 可调用 `transcribe`。插件使用用户配置的外部 ASR 服务，发布包包含转写接口和工作流技能。已通过 AudioCpp 实测 Qwen3-ASR-0.6B GGUF 普通话转写。配置方法和调用示例见[外部语音转写](#外部语音转写)。

## 安装

当前运行包面向 Windows x64，曾在 DSH 0.2.2-rc.5 上验证。插件声明的 DSH 版本范围为 ">=0.2.2-rc.5 <0.3.0"，其他版本和平台的兼容性待验证。

1. 下载并解压完整插件目录。
2. 双击 [install.cmd](install.cmd)。等待显示安装完成。脚本需要联网，首次会下载便携版 Python、Node.js 和 Python 依赖。若 PATH 中已有同目录安装的 FFmpeg 和 FFprobe，脚本会复用这两个程序，否则下载预编译包。程序保存在插件目录下，无需管理员权限或预装 MSYS2，也无需修改系统 PATH。中断后可以重新运行。
3. 在 DSH 插件管理器中添加包含 [package.json](package.json) 的目录并启用「信息掠夺者」。在目标工作区输入 `/information-raider` 后附上文件路径或视频链接。

命令行安装可在插件目录运行：

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\runtime\setup-runtime.ps1
~~~

如果安装机无法访问 GitHub，可以用浏览器或另一台机器下载[固定版本的 FFmpeg ZIP](https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip)，再给上述命令加 `-FFmpegArchive "C:\下载目录\ffmpeg-9.1-essentials_build.zip"`。脚本会校验同一个 SHA-256。其余依赖仍需联网获取。

### 可选的源码构建

需要 LGPL 构建时，先用同一 PowerShell 命令加 `-BuildFromSource` 跳过预编译 FFmpeg 下载，再在 [MSYS2](https://www.msys2.org/) UCRT64 终端运行以下命令。首次配置 MSYS2 时先用 `pacman -Syu` 更新，若提示关闭终端，重新打开后再次更新。

~~~bash
pacman -S --needed git make mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-nasm
bash runtime/bin/build-ffmpeg.sh
~~~


## 快速开始

把录屏和字幕放到工作区后，可以在 DSH 中发送下面这段指令。

~~~text
/information-raider
请结合 materials/tutorial.mp4 和 materials/tutorial.srt，
为第一次接触这个工具的同事写一份操作指南。
列出前置条件、操作步骤和预期结果，在关键步骤处附截图和视频时间码。
~~~

默认在工作区的 `deliverables/` 下生成独立目录。从 `00_总览与目录.md` 开始阅读，文档末尾会列出实际采用的材料和定位信息。需要生成视频副本、截图或故事板时，会话需要工作区写权限。

## 支持的材料

| 材料 | 可提取的信息 |
| --- | --- |
| B 站、YouTube 视频 | 可访问的已有字幕和时间码。需要画面时，可从可访问的视频取得本地视频轨 |
| SRT、VTT、带时间码的 JSON | 字幕文本和时间码 |
| 本地视频 | 内嵌软字幕、烧录字幕 OCR、故事板、截图和外部 ASR 转写 |
| 本地音频 | 外部 ASR 转写 |
| 截图 | 可见文字的 OCR 结果 |
| UTF-8 文本、Markdown | 按行读取并分页 |
| PDF、Office 文件、网页 | 由技能调用当前 DSH 会话可用的宿主工具读取 |

已有字幕可直接读取。需要口述内容时，Agent 可以调用外部 ASR。烧录字幕的时间由画面采样估算。故事板和烧录字幕默认处理从起点开始的 60 秒，长视频可指定时段分批处理。在线字幕不可用时，可以提供已有的 SRT 或 VTT 文件继续处理。

### 外部语音转写

在 DSH 宿主的 ASR 配置中设置 `baseUrl` 和服务注册的 `model`。例如，AudioCpp 本地服务加载 Qwen3-ASR 后，可将以下内容写入该配置文件。模型 ID 以服务的 `GET /v1/models` 返回值为准。

```json
{"baseUrl":"http://127.0.0.1:8080/v1","model":"qwen3-asr","language":"zh"}
```

配置文件是 `$DSH_HOME/asr.json`，未设置 `DSH_HOME` 时使用用户目录下的 `.dsh/asr.json`。宿主环境变量 `DSH_ASR_BASE_URL`、`DSH_ASR_MODEL`、`DSH_ASR_LANG`、`DSH_ASR_KEY` 优先于对应文件字段 `baseUrl`、`model`、`language`、`key`。语言可省略，由服务检测。需要认证时设置 Key。插件使用本机 HTTP 或 HTTPS，将所选区间的 16 kHz 单声道 WAV 发送至配置地址下的 `/audio/transcriptions`。模型和运行器由用户提供。

Agent 可调用 `information_raider_read`，例如传入 `{"operation":"transcribe","source":"录屏.mp4","start":15,"end":45,"language":"zh"}`。路径必须位于当前工作区。每次最多处理 45 秒，长素材用连续窗口分段。返回 `text`、源文件时间轴上的 `cues` 和实际处理范围 `window`。时间精度为 `segment` 时使用服务给出的分段时间，为 `window` 时只定位到整段请求范围。`missing` 表示服务返回空转写，`no_audio` 表示素材没有音轨。

### 在线字幕授权

在线访问、自动采集和下载应符合平台条款，并取得必要许可或具备其他适用依据。对外发布字幕、截图、片段或整理文档前，另行核对引用和传播权。凭证仅用于账号访问。权限不明确时，请提供有权处理的本地素材。[YouTube 服务条款](https://www.youtube.com/t/terms) · [哔哩哔哩用户协议](https://www.bilibili.com/blackboard/protocal/licence.html)

B 站默认匿名请求。若需要登录后可访问的轨道，可为启动 DSH 的宿主进程设置 `INFORMATION_RAIDER_BILI_CREDENTIAL`，值为现有凭证 JSON 的路径。YouTube 可通过 `INFORMATION_RAIDER_YOUTUBE_COOKIES` 指定获授权的 Netscape Cookie 文件，也可在请求中说明所需字幕语言。凭证文件应保存在仓库之外。

## 仓库结构

~~~text
information-raider/
├── README.md                 # 安装、使用和开发说明
├── package.json              # 插件元数据和 DSH 兼容范围
├── cordis.patch.yml          # Host 加载配置
├── index.js                  # 注册技能和读取工具
├── media.mjs                 # 平台字幕和媒体任务调度
├── worker.py                 # 本地媒体处理
├── icon.png                  # 插件图标
├── locale/                   # 中英文插件元数据
├── skills/information-raider/ # 材料阅读与文档交付流程
├── vendor/
│   ├── dsh-bili-watch/        # B 站字幕组件
│   ├── dsh-video-storyboard/  # 字幕解析等复用组件
│   ├── ppocrv6-ocr/           # OCR 引擎与测试
│   └── node_modules/         # 随附的 JavaScript 依赖
├── runtime/
│   ├── bin/                  # FFmpeg 构建脚本和本地产物
│   ├── models/               # PP-OCRv6 检测与识别模型
│   └── setup-runtime.ps1     # 建立本地 Python 虚拟环境
└── COPY-MANIFEST.json        # 组件版本、原始哈希和脱敏改动记录
~~~

## 开发与贡献

开发时可在 DSH 插件管理器中加载本地目录。修改后重新加载插件，用一份短 SRT 和一段自备录屏试跑，核对字幕时间码、截图路径和生成文档中的相对链接。提交 Issue 或 PR 时，请附上 DSH 版本、操作系统、输入类型、复现步骤及预期结果。用可公开的素材复现问题，提交前去掉凭证和个人数据。

## 发布与许可

默认安装从第三方发布页获取并校验 Gyan.dev 的 Windows Essentials 预编译包。仓库随附源码构建脚本供需要 LGPL 构建的用户使用。另行分发下载或构建的程序时，请按实际构建履行对应义务。 [Gyan.dev 发布页](https://github.com/GyanD/codexffmpeg/releases/tag/9.1) · [FFmpeg 许可说明](https://ffmpeg.org/legal.html)

项目自有代码（含 OCR 配套脚本）按 [MIT](LICENSE) 发布。PP-OCRv6 权重按 [Apache-2.0](runtime/models/LICENSE) 分发。其他组件的许可及来源见 [第三方声明](THIRD_PARTY_NOTICES.md)。
