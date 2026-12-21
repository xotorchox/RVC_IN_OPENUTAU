"""High-level build orchestration shared by the tk GUI and CLI."""
import os
import re
import shutil
import zipfile

from . import build_voicebank, convert_precision, downloader, rvc_convert

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT_ROOT = os.path.join(ROOT, "output")
RVC_CACHE_DIR = os.path.join(ROOT, "models", "rvc")
LANGUAGES = build_voicebank.LANGUAGES
PRECISIONS = ("fp32", "fp16", "int8")


def sanitize_folder_id(name):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(name or "")).strip(" .")
    s = re.sub(r"\s+", "_", s)
    return s or "RVC_Voicebank"


def ensure_utai_model(log=print):
    """Return score2cv path, downloading it online only after license acceptance."""
    if not downloader.is_accepted():
        raise downloader.LicenseNotAccepted(
            "使用前需要先阅读并同意 UtaiSynthesizer 协议（NOTICE-UtaiSynthesizer.md）。"
        )
    if downloader.is_model_ready(verify=True):
        log(f"Utai 模型已存在且校验通过，跳过下载: {downloader.SCORE2CV_PATH}")
        return str(downloader.SCORE2CV_PATH)
    log("未找到有效的 score2cv_768.onnx，准备在线下载到 models/utai/auxiliary/")
    return str(downloader.download_score2cv(log=log))


def _cache_is_fresh(src, cached):
    return (
        os.path.isfile(cached)
        and os.path.getmtime(cached) >= os.path.getmtime(src)
        and os.path.getsize(cached) > 0
    )


def prepare_rvc_model(path, log=print):
    """Accept a standard RVC .pth (converted/cached) or an already-built .onnx."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 RVC 模型文件: {path}")
    src = os.path.abspath(path)
    ext = os.path.splitext(src)[1].lower()
    if ext == ".onnx":
        return src
    if ext != ".pth":
        raise ValueError("RVC 模型需要是 .pth（标准 RVC 模型）或 .onnx（已转换模型）")
    os.makedirs(RVC_CACHE_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    out = os.path.join(RVC_CACHE_DIR, stem + ".onnx")
    if _cache_is_fresh(src, out):
        log(f"检测到已转换的 RVC ONNX，跳过转换: {out}")
        return out
    log("检测到标准 RVC .pth 模型，准备转换为 ONNX（首次使用该模型时执行一次）。")
    rvc_convert.convert_pth_to_onnx(src, out, log=log)
    return out


def prepare_rvc_index(path, log=print):
    """Accept a standard RVC FAISS .index (extracted/cached) or an already-built .npy."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 RVC KNN 索引: {path}")
    src = os.path.abspath(path)
    ext = os.path.splitext(src)[1].lower()
    if ext == ".npy":
        return src
    if ext != ".index":
        raise ValueError("KNN 索引需要是 .index（标准 RVC 索引）或 .npy（已提取索引）")
    os.makedirs(RVC_CACHE_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    out = os.path.join(RVC_CACHE_DIR, stem + ".npy")
    if _cache_is_fresh(src, out):
        log(f"检测到已提取的 KNN NPY，跳过转换: {out}")
        return out
    log("检测到标准 RVC .index 索引，准备提取为 .npy（首次使用该索引时执行一次）。")
    rvc_convert.extract_index_to_npy(src, out, log=log)
    return out


def make_zip_dir(src_dir, zip_path, log=print):
    src_dir = os.path.abspath(src_dir)
    zip_path = os.path.abspath(zip_path)
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    base = os.path.basename(src_dir)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git"))
            for fname in sorted(files):
                if fname in ("Thumbs.db", ".DS_Store"):
                    continue
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, src_dir).replace("\\", "/")
                zf.write(full, f"{base}/{rel}")
    log(f"已打包: {zip_path} ({os.path.getsize(zip_path) / 1e6:.2f} MB)")
    return zip_path


def build_all(out_root=None,
              folder_id="RVC_Voicebank",
              rvc_model="",
              rvc_onnx="",
              rvc_index="",
              avatar="",
              portrait="",
              extra_readme="",
              name="RVC Voicebank",
              author="RVC wrapper (no training)",
              voice="",
              version="1.0",
              web="https://github.com/openutau/OpenUtau",
              langs=None,
              precisions=("fp32",),
              make_zip=True,
              overwrite=False,
              use_knn=True,
              knn_ratio=0.75,
              protect=0.33,
              log=print):
    """Build FP32 and optional FP16/INT8 voicebanks, then zip them."""
    if not name or not str(name).strip():
        raise ValueError("音库名称不能为空")
    rvc_model = rvc_model or rvc_onnx
    if not rvc_model or not os.path.isfile(rvc_model):
        raise FileNotFoundError(f"找不到 RVC 模型文件: {rvc_model}")
    if use_knn and (not rvc_index or not os.path.isfile(rvc_index)):
        raise FileNotFoundError(f"找不到 RVC KNN 索引: {rvc_index}")
    if not use_knn and rvc_index and not os.path.isfile(rvc_index):
        rvc_index = ""
    for label, path in (("头像", avatar), ("立绘", portrait), ("条款/README", extra_readme)):
        if path and not os.path.isfile(path):
            raise FileNotFoundError(f"找不到{label}文件: {path}")

    langs = [x.strip().lower() for x in (langs or LANGUAGES) if str(x).strip()]
    bad_langs = [x for x in langs if x not in LANGUAGES]
    if bad_langs:
        raise ValueError(f"不支持的语言: {bad_langs}")
    if not langs:
        raise ValueError("至少选择一种语言")
    precisions = tuple(dict.fromkeys(str(x).strip().lower() for x in (precisions or ["fp32"]) if str(x).strip()))
    bad_prec = [x for x in precisions if x not in PRECISIONS]
    if bad_prec:
        raise ValueError(f"不支持的精度: {bad_prec}")
    if "fp32" not in precisions:
        precisions = ("fp32",) + precisions

    if os.environ.get("RVCVB_FRONTEND_ONNX"):
        score2cv = os.environ["RVCVB_FRONTEND_ONNX"]
    else:
        score2cv = ensure_utai_model(log=log)

    out_root = os.path.abspath(out_root or DEFAULT_OUTPUT_ROOT)
    folder_id = sanitize_folder_id(folder_id or name)
    base_dir = os.path.join(out_root, folder_id)
    targets = [base_dir]
    if "fp16" in precisions:
        targets.append(base_dir + "_FP16")
    if "int8" in precisions:
        targets.append(base_dir + "_INT8")
    if not overwrite:
        existing = [p for p in targets if os.path.exists(p)]
        if existing:
            raise FileExistsError(
                "输出目录已存在：" + ", ".join(existing) + "；请勾选“覆盖已有输出”或更换输出文件夹/音库 ID。"
            )
    else:
        for p in targets:
            if os.path.exists(p):
                shutil.rmtree(p)
        for p in targets:
            zp = p + ".zip"
            if os.path.exists(zp):
                os.remove(zp)

    os.makedirs(out_root, exist_ok=True)
    log("=" * 60)
    log("准备 RVC 模型与 KNN 索引")
    rvc_onnx_path = prepare_rvc_model(rvc_model, log=log)
    rvc_index_path = prepare_rvc_index(rvc_index, log=log) if use_knn else ""

    meta = {
        "name": str(name).strip(),
        "author": str(author or "").strip(),
        "voice": str(voice or "").strip(),
        "version": str(version or "").strip(),
        "web": str(web or "").strip(),
        "avatar": avatar,
        "portrait": portrait,
    }

    log("=" * 60)
    log(f"构建 FP32 音库: {base_dir}")
    build_voicebank.build_voicebank(
        out_dir=base_dir,
        score2cv=score2cv,
        rvc_onnx=rvc_onnx_path,
        rvc_index=rvc_index_path,
        avatar=avatar,
        portrait=portrait,
        meta=meta,
        langs=langs,
        extra_readme=extra_readme,
        use_knn=use_knn,
        knn_ratio=float(knn_ratio),
        protect=float(protect),
    )

    results = {"base_dir": base_dir, "base_name": meta["name"], "dirs": {"fp32": base_dir}, "zips": {}}
    for precision in precisions:
        if precision == "fp32":
            continue
        out_dir = base_dir + "_" + precision.upper()
        log("-" * 60)
        log(f"生成 {precision.upper()} 版本: {out_dir}")
        convert_precision.convert_voicebank(base_dir, out_dir, precision, log=log)
        results["dirs"][precision] = out_dir

    if make_zip:
        log("-" * 60)
        log("打包 zip")
        for precision, d in results["dirs"].items():
            results["zips"][precision] = make_zip_dir(d, d + ".zip", log=log)

    log("=" * 60)
    log("全部完成。输出目录: " + out_root)
    return results