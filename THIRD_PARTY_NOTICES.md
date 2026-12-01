# 第三方声明

项目自有代码（含 PP-OCRv6 配套脚本）采用 [MIT](LICENSE)。随仓库分发的组件保留各自的授权和版权声明。

- [dsh-bili-watch 0.4.22](vendor/dsh-bili-watch/LICENSE) · MIT。保留[上游第三方声明](vendor/dsh-bili-watch/THIRD_PARTY_NOTICES.md)，其范围为上游包。
- [dsh-video-storyboard 0.4.3](vendor/dsh-video-storyboard/LICENSE) · MIT 源码。保留 [NOTICE](vendor/dsh-video-storyboard/NOTICE)。演示图片通过上游链接查阅。
- JavaScript 依赖按 [复制清单](COPY-MANIFEST.json) 所列版本分发，各包目录保留自身许可和版权声明。
- PP-OCRv6 检测和识别模型采用 [Apache-2.0](runtime/models/LICENSE)。权重来源和配置说明见 [模型说明](runtime/models/README.md)。

Python、Node.js、Python wheels（包括 yt-dlp、OpenCV 和 ONNX Runtime）由用户本地安装。默认安装从 [Gyan.dev 9.1 Essentials](https://github.com/GyanD/codexffmpeg/releases/tag/9.1) 下载 FFmpeg 和 FFprobe。该预编译包采用 GPL。也可在本地从 FFmpeg 上游源码构建 LGPL 版本。另行分发本地产物时应复核实际构建的授权条件。
