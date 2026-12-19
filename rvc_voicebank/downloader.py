"""Online downloader for the UtaiSynthesizer auxiliary model.

The model is never bundled in this repository.  Before the first download the
user must read and accept NOTICE-UtaiSynthesizer.md; the acceptance and model
hash are cached under models/utai so later runs skip the download.
"""
import hashlib
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UTAI_DIR = ROOT / "models" / "utai"
AUX_DIR = UTAI_DIR / "auxiliary"
SCORE2CV_PATH = AUX_DIR / "score2cv_768.onnx"
SCORE2CV_JSON_PATH = AUX_DIR / "score2cv_768.json"
STATE_PATH = UTAI_DIR / "license_accepted.json"
NOTICE_PATH = ROOT / "NOTICE-UtaiSynthesizer.md"

SCORE2CV_SIZE = 181_416_226
SCORE2CV_SHA256 = "35d081de21595e0f95dd36b67f22763ffc5b24dfe34520c8e3f03a73c57756bc"
SCORE2CV_URLS = [
    "https://huggingface.co/datasets/yasoukyoku/utai-runtimes/resolve/main/models/auxiliary/score2cv_768.onnx",
    "https://hf-mirror.com/datasets/yasoukyoku/utai-runtimes/resolve/main/models/auxiliary/score2cv_768.onnx",
]


class LicenseNotAccepted(RuntimeError):
    pass


def _sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def notice_sha256():
    if not NOTICE_PATH.is_file():
        return ""
    return _sha256_file(NOTICE_PATH)


def read_notice():
    return NOTICE_PATH.read_text(encoding="utf-8") if NOTICE_PATH.is_file() else "未找到 NOTICE-UtaiSynthesizer.md"


def is_accepted():
    """True only when the current NOTICE file was accepted by the user."""
    if not NOTICE_PATH.is_file() or not STATE_PATH.is_file():
        return False
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(data.get("accepted")) and data.get("notice_sha256") == notice_sha256()


def accept_license():
    UTAI_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "accepted": True,
        "notice_file": "NOTICE-UtaiSynthesizer.md",
        "notice_sha256": notice_sha256(),
        "accepted_at": datetime.now(timezone.utc).isoformat(),
    }
    STATE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def model_exists(path=None):
    p = Path(path) if path else SCORE2CV_PATH
    return p.is_file() and p.stat().st_size == SCORE2CV_SIZE


def verify_model(path=None):
    p = Path(path) if path else SCORE2CV_PATH
    if not model_exists(p):
        return False
    return _sha256_file(p) == SCORE2CV_SHA256


def is_model_ready(path=None, verify=True):
    """Model is present (and optionally hash-verified)."""
    p = Path(path) if path else SCORE2CV_PATH
    if not model_exists(p):
        return False
    if verify:
        return verify_model(p)
    return True


def is_ready_for_build(path=None, verify=True):
    """Ready means the model is downloaded AND the current notice was accepted."""
    return is_accepted() and is_model_ready(path, verify=verify)


def download_file(urls, dest, expected_size=None, expected_sha256=None,
                  progress=None, log=print, timeout=60):
    """Download one file from the first working URL, verify it and atomically rename."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in urls:
        tmp = dest.with_name(dest.name + ".part")
        try:
            if tmp.exists():
                tmp.unlink()
            log(f"开始下载: {url}")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "RVC-OpenUtau-VoicebankBuilder/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                header_size = resp.headers.get("Content-Length")
                total = int(header_size) if header_size and header_size.isdigit() else (expected_size or 0)
                done = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
            if expected_size is not None and tmp.stat().st_size != expected_size:
                raise RuntimeError(f"文件大小不符: {tmp.stat().st_size} != {expected_size}")
            if expected_sha256:
                got = _sha256_file(tmp)
                if got.lower() != expected_sha256.lower():
                    raise RuntimeError(f"SHA256 校验失败: {got} != {expected_sha256}")
            os.replace(tmp, dest)
            log(f"下载完成: {dest}")
            return dest
        except Exception as exc:  # try next mirror
            last_err = exc
            log(f"下载失败（{url}）: {exc}")
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
    raise RuntimeError(f"所有下载源都失败: {last_err}")


def download_score2cv(progress=None, log=print, force=False):
    """Ensure score2cv_768.onnx exists locally.  Requires prior license acceptance."""
    if not is_accepted():
        raise LicenseNotAccepted(
            "请先阅读并同意 NOTICE-UtaiSynthesizer.md 中的 UtaiSynthesizer 协议，然后才能下载模型。"
        )
    if not force and is_model_ready(verify=False) and verify_model():
        log(f"检测到已下载且校验通过的模型，跳过下载: {SCORE2CV_PATH}")
        return SCORE2CV_PATH
    AUX_DIR.mkdir(parents=True, exist_ok=True)
    download_file(
        SCORE2CV_URLS,
        SCORE2CV_PATH,
        expected_size=SCORE2CV_SIZE,
        expected_sha256=SCORE2CV_SHA256,
        progress=progress,
        log=log,
    )
    if not verify_model():
        raise RuntimeError("下载后的模型校验失败")
    log("score2cv_768.onnx 已就绪（模型保存在项目 models/utai/auxiliary/ 内）")
    return SCORE2CV_PATH