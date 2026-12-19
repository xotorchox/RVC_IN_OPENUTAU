"""RVC .pth -> ONNX export and FAISS .index -> .npy extraction.

Standard RVC voice models are distributed as a PyTorch checkpoint (.pth) plus a
FAISS retrieval index (.index).  The voicebank builder works on the converted
ONNX graph and float32 KNN matrix, so this module performs that conversion
automatically and caches the results under ``models/rvc/``.

The RVC architecture module ``rvc_v2.py`` and the export logic below are
derived from UtaiSynthesizer's converter (GNU AGPL-3.0, see
``LICENSE-UtaiSynthesizer.txt`` and ``NOTICE-UtaiSynthesizer.md``), which in
turn ports the RVC export architecture (RVC-Project, MIT).
"""
import json
import os
from pathlib import Path


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "转换 RVC .pth 模型需要安装 PyTorch。请先运行: pip install torch"
            "（也可以参考 README 安装 CPU 版）"
        ) from exc
    return torch


def convert_pth_to_onnx(input_path, output_path, log=print):
    """Export a standard RVC v1/v2 f0 .pth checkpoint to ONNX.

    The exported graph has the exact contract expected by build_voicebank.py:
    phone, phone_lengths, pitch, pitchf, sid, rnd -> audio.
    """
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到 RVC .pth 模型: {input_path}")

    torch = _require_torch()
    from .rvc_v2 import build_from_checkpoint, sr2sr

    log(f"正在读取 RVC 模型: {input_path}")
    checkpoint = torch.load(str(input_path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("无法识别的 RVC .pth 文件：顶层不是 checkpoint 字典")

    config = checkpoint.get("config")
    if config is None or not isinstance(config, (list, tuple)) or len(config) < 18:
        raise ValueError("RVC .pth 缺少可用的 config 列表，无法导出 ONNX")

    version = checkpoint.get("version", "v1")
    if checkpoint.get("f0", 1) != 1:
        raise ValueError("暂不支持无音高(nof0)的 RVC 模型")

    try:
        model = build_from_checkpoint(checkpoint, deterministic=False)
    except Exception as exc:
        raise RuntimeError(f"加载 RVC .pth 权重失败: {exc}") from exc

    # build_voicebank.py expects the scalar sid input (exactly like the official
    # RVC ONNX export).  For checkpoints that contain a speaker list, keep the
    # scalar sid graph too; sid selects one speaker row.
    model.export_spk_mix = False

    features_dim = 256 if version == "v1" else 768
    inter_channels = int(config[2])
    sample_rate = config[-1]
    if isinstance(sample_rate, str):
        if sample_rate not in sr2sr:
            raise ValueError(f"不支持的 RVC 采样率标记: {sample_rate!r}")
        sample_rate = sr2sr[sample_rate]
    n_speakers = int(checkpoint["weight"]["emb_g.weight"].shape[0])

    seq_len = 200
    phone = torch.randn(1, seq_len, features_dim)
    phone_lengths = torch.tensor([seq_len], dtype=torch.int64)
    pitch = torch.randint(1, 256, (1, seq_len), dtype=torch.int64)
    pitchf = 150.0 + 100.0 * torch.rand(1, seq_len)
    pitchf[:, 40:60] = 0.0  # exercise the unvoiced branch during tracing
    sid = torch.zeros(1, dtype=torch.int64)
    rnd = torch.randn(1, inter_channels, seq_len)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.stem + ".tmp.onnx")
    if tmp_path.exists():
        tmp_path.unlink()

    log(f"正在导出 RVC ONNX（{version}，{sample_rate} Hz，{features_dim} 维特征）...")
    try:
        torch.onnx.export(
            model,
            (phone, phone_lengths, pitch, pitchf, sid, rnd),
            str(tmp_path),
            input_names=["phone", "phone_lengths", "pitch", "pitchf", "sid", "rnd"],
            output_names=["audio"],
            dynamic_axes={
                "phone": {1: "seq_len"},
                "pitch": {1: "seq_len"},
                "pitchf": {1: "seq_len"},
                "rnd": {2: "seq_len"},
                "audio": {2: "audio_len"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

        import onnx
        onnx_model = onnx.load(str(tmp_path))
        onnx.checker.check_model(onnx_model)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    if output_path.exists():
        output_path.unlink()
    os.replace(tmp_path, output_path)

    config_path = output_path.with_suffix(".json")
    config_data = {
        "type": "rvc",
        "version": version,
        "features_dim": features_dim,
        "sample_rate": int(sample_rate),
        "hop_ms": 10,
        "n_speakers": n_speakers,
        "noise": {
            "rnd_input": [1, inter_channels, "T"],
            "default_scale": 0.66666,
        },
        "inputs": ["phone", "phone_lengths", "pitch", "pitchf", "sid", "rnd"],
        "min_frames": 12,
    }
    config_path.write_text(
        json.dumps(config_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    log(
        f"RVC .pth 已转换为 ONNX: {output_path} "
        f"({version}, {sample_rate} Hz, {features_dim} 维, {n_speakers} speakers)"
    )
    return output_path


def extract_index_to_npy(input_path, output_path, log=print):
    """Extract float32 feature vectors from a FAISS .index file into .npy."""
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到 RVC KNN 索引: {input_path}")

    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "提取 RVC .index 索引需要安装 faiss-cpu。请先运行: pip install faiss-cpu"
        ) from exc
    import numpy as np

    log(f"正在读取 FAISS 索引: {input_path}")
    with open(input_path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    try:
        index = faiss.deserialize_index(raw)
    except Exception as exc:
        raise RuntimeError(f"无法读取 FAISS .index 文件: {exc}") from exc

    n = int(index.ntotal)
    dim = int(index.d)
    if n <= 0:
        raise ValueError("FAISS 索引为空，无法提取 KNN 向量")

    try:
        vectors = index.reconstruct_n(0, n)
    except Exception as exc:
        raise RuntimeError(f"FAISS 索引不支持向量重建: {exc}") from exc
    vectors = np.ascontiguousarray(vectors.astype(np.float32))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".part")
    if tmp_path.exists():
        tmp_path.unlink()
    with open(tmp_path, "wb") as f:
        np.save(f, vectors)
    if output_path.exists():
        output_path.unlink()
    os.replace(tmp_path, output_path)

    log(f"RVC .index 已提取为 NPY: {output_path} ({n} x {dim}, float32)")
    return output_path