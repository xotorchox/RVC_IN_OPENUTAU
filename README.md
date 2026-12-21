# RVC → OpenUtau 音库构建器

用 tkinter GUI 或命令行，把标准 RVC 音色模型（`.pth` + `.index`）转换成 OpenUtau 可导入的 DiffSinger 兼容音库。

- 支持可选语言词典：日语 `ja`、中文 `zh`、英语 `en`、西班牙语 `es`、法语 `fr`、德语 `de`、韩语 `ko`
- 支持生成 FP16、INT8 量化版本（FP32 始终生成）
- 支持导入头像、立绘、名称、作者、voice、版本、网站等信息
- 可选择是否打包 zip
- 仓库**不包含任何模型权重**

## 目录结构

```
gui.py                     tkinter 图形界面
cli.py                     命令行入口
rvc_voicebank/             构建与转换代码
data/utai/                 从 UtaiSynthesizer 取用的小型表/词典依赖（非模型）
data/openutau/             英语 G2P 词典包
models/                    在线下载的模型与用户选择的模型（已 .gitignore）
output/                    构建结果输出目录（已 .gitignore）
NOTICE-UtaiSynthesizer.md  UtaiSynthesizer 第三方声明
LICENSE                    AGPL-3.0 全文
LICENSE-UtaiSynthesizer.txt
LICENSE-OpenUtau.txt
```

## 安装环境

需要 Python 3.11+，并安装 `requirements.txt`（包含用于转换 `.pth` / `.index` 的 PyTorch 和 faiss-cpu）：

```bash
pip install -r requirements.txt
```

如果只需要 CPU 版 PyTorch，可以先装 CPU 轮子再装其余依赖：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Windows 下建议在项目里创建虚拟环境：

```bat
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## 模型说明（重要）

### 1. UtaiSynthesizer 模型：只在线下载，不随仓库附带

首次使用前，GUI 会弹出 `NOTICE-UtaiSynthesizer.md` 的完整协议声明，必须勾选同意后才能下载：

- 下载文件：`score2cv_768.onnx`
- 下载位置：`models/utai/auxiliary/score2cv_768.onnx`（项目文件夹内）
- 下载源：HuggingFace 官方源，失败时自动尝试 `hf-mirror.com`
- 下载后会做文件大小和 SHA256 校验
- 同意状态保存在 `models/utai/license_accepted.json`

如果模型已经下载且协议已经同意，之后不会重复下载。

命令行方式：

```bash
# 先查看协议
python cli.py download-models --show-notice

# 阅读后确认同意并下载（模型已存在且校验通过时会跳过下载）
python cli.py download-models --accept-utai-license
```

### 1.1 可选：使用自训练前端模型

设置环境变量 `RVCVB_FRONTEND_ONNX` 指向符合 `self_tokens` / `self_durs` / `self_f0` 输入接口的 ONNX 声学前端后，构建时会跳过 Utai `score2cv_768.onnx` 的协议确认与下载，直接使用该前端生成 `acoustic.onnx`。未设置该环境变量时仍使用上面的 Utai 模型。

可选环境变量 `RVCVB_AP_SAMPLE` 指向一个 44.1 kHz 呼吸采样 WAV；设置后 `AP` 帧会注入该呼吸声。

### 2. RVC 音色模型文件：由用户在 GUI 或 CLI 中选择

标准 RVC 模型文件即可，不需要用户自己提前转 ONNX：

- RVC 模型 `.pth`（必填，标准 RVC v1/v2 f0 模型；暂不支持 nof0）
- KNN 索引 `.index`（启用 KNN 时必填，可在 GUI 中取消勾选）
- 已转换的 `.onnx` / `.npy` 也兼容，可直接选择
- 头像图片（可选）
- 立绘图片（可选）
- 使用条款 / README 文件（可选，会原样复制进音库）

首次使用某个 `.pth` / `.index` 时，程序会自动转换并缓存到项目 `models/rvc/` 目录（已 `.gitignore`，不会上传）：

- `xxx.pth` → `models/rvc/xxx.onnx`
- `xxx.index` → `models/rvc/xxx.npy`

原 `.pth` / `.index` 文件不会被修改；同一个模型第二次构建会直接复用缓存。

## 图形界面

```bash
python gui.py
```

使用流程：

1. 点击“查看 Utai 协议并下载模型”，阅读并同意协议后在线下载 `score2cv_768.onnx`
2. 选择 RVC `.pth` 模型和 `.index` 索引（也支持 `.onnx` / `.npy`），可选导入头像、立绘、使用条款文件
3. 填写音库名称、作者、voice、版本、网站、输出文件夹 ID
4. 勾选需要的语言
5. 勾选是否生成 FP16 / INT8 以及是否打包 zip
6. 点击“开始构建”，完成后可点击“打开输出目录”

## 命令行

```bash
python cli.py build \
  --rvc-model path/to/model.pth \
  --rvc-index path/to/model.index \
  --avatar path/to/avatar.jpg \
  --portrait path/to/portrait.png \
  --extra-readme path/to/README.txt \
  --name "RVC Voicebank" \
  --author "RVC wrapper (no training)" \
  --voice "RVC Voicebank v1.0" \
  --version 1.0 \
  --langs ja,zh,en \
  --precision fp32,fp16,int8 \
  --folder-id RVC_Voicebank \
  --out output
```

常用参数：

- `--rvc-model`：RVC `.pth`（或已转换的 `.onnx`）；旧参数名 `--rvc-onnx` 仍可用
- `--rvc-index`：RVC `.index`（或已提取的 `.npy`）
- `--precision`：`fp32`、`fp16`、`int8` 逗号组合，默认 `fp32,fp16,int8`
- `--langs`：`ja,zh,en,es,fr,de,ko` 逗号组合
- `--no-knn`：不使用 KNN 索引
- `--no-zip`：不打包 zip
- `--overwrite`：覆盖已有输出目录和 zip

## 输出文件

每个版本都会生成独立目录，并在勾选“打包 zip”时生成同名 `.zip`：

```
output/
  RVC_Voicebank/             FP32
  RVC_Voicebank_FP16/        FP16
  RVC_Voicebank_INT8/        INT8
  RVC_Voicebank.zip
  RVC_Voicebank_FP16.zip
  RVC_Voicebank_INT8.zip
```

音库内包含 `character.txt`、`character.yaml`、`dsconfig.yaml`、模型文件和所选语言词典；`portrait_height` 固定为 `0`（自动高度）。每个音库都会附带 `NOTICE-UtaiSynthesizer.md`；如果选择了条款/README 文件，也会原样复制进去。

## 协议与许可

- **音源本身的条款**：由音源提供者决定。请在导入前自行确认；如果选择了对应的 `README.txt`，会原样复制到音库中，不修改内容。
- **本仓库代码**：除另有说明外，按 GNU Affero General Public License v3.0（AGPL-3.0）分发，全文见根目录 `LICENSE`。`rvc_voicebank/rvc_v2.py` 与 `rvc_voicebank/rvc_convert.py` 中的 RVC 导出逻辑来自 UtaiSynthesizer converter（其 RVC 架构源自 RVC-Project MIT 代码），按 AGPL-3.0 分发；具体声明见 `NOTICE-RVC-converter.md` 和 `NOTICE-UtaiSynthesizer.md`。
- **UtaiSynthesizer 模型权重**：不随本仓库分发；如在线下载，相关权重遵循 `NOTICE-UtaiSynthesizer.md` 和 `LICENSE-UtaiSynthesizer.txt`，仅非商业使用。
- **OpenUtau 词典数据**：`data/openutau/g2p-arpabet-plus.zip` 来自 OpenUtau，遵循 `LICENSE-OpenUtau.txt`（MIT）。
- 本仓库不包含 `score2cv_768.onnx`、RVC 音色模型或任何生成的音库文件，均需通过下载或用户自行提供。