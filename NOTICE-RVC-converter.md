# RVC 转换代码的第三方声明

本仓库包含以下从 UtaiSynthesizer 及 RVC 项目移植/改写的代码：

## `rvc_voicebank/rvc_v2.py`

- 来源：UtaiSynthesizer 的 `converter/architectures/rvc_v2.py`
- 上游：Retrieval-based-Voice-Conversion-WebUI（RVC-Project，MIT）
  https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
- 说明：UtaiSynthesizer 以 GNU AGPL-3.0 分发其 converter；该文件是从 RVC
  20240604 的 RVC v1/v2 f0 推理网络移植到 PyTorch ONNX 导出的版本。

## `rvc_voicebank/rvc_convert.py`

- 来源：改写自 UtaiSynthesizer 的以下脚本：
  - `converter/convert.py` 中的 `convert_rvc`（RVC `.pth` → ONNX 导出逻辑）
  - `converter/extract_index.py`（FAISS `.index` → `.npy` 向量提取逻辑）
- 说明：在原逻辑基础上做了路径缓存、错误处理和输入校验适配，去掉了只用于
  UtaiSynthesizer 后端的额外检查。

## 许可

上述 UtaiSynthesizer 相关代码按 GNU Affero General Public License v3.0 分发，
完整许可见仓库根目录的 `LICENSE-UtaiSynthesizer.txt`；
UtaiSynthesizer 的第三方声明见 `NOTICE-UtaiSynthesizer.md`。
RVC 原始架构来自 RVC-Project（MIT License）。

这些声明适用于本仓库新增的转换代码，不改变 OpenUtau 词典数据等其它文件
各自的许可。