#!/usr/bin/env python3
"""Command line interface for the RVC -> OpenUtau voicebank builder."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rvc_voicebank import builder, downloader  # noqa: E402


def _print_download_progress(done, total):
    if total:
        pct = int(done * 100 / total)
        if pct != getattr(_print_download_progress, "_last", -1) and pct % 5 == 0:
            _print_download_progress._last = pct
            print(f"  下载进度: {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)")


def cmd_download(args):
    if args.show_notice:
        print(downloader.read_notice())
        print("-" * 60)
    if not downloader.is_accepted():
        if not args.accept_utai_license:
            print("尚未同意 UtaiSynthesizer 协议。请先阅读 NOTICE-UtaiSynthesizer.md：")
            print(f"  {downloader.NOTICE_PATH}")
            print("阅读后使用 --accept-utai-license 确认同意，再进行下载。")
            return 2
        downloader.accept_license()
        print("已记录同意 UtaiSynthesizer 协议（NOTICE-UtaiSynthesizer.md）。")
    try:
        downloader.download_score2cv(
            progress=_print_download_progress,
            log=print,
            force=args.force,
        )
        return 0
    except Exception as exc:
        print(f"下载失败: {exc}", file=sys.stderr)
        return 1


def cmd_build(args):
    langs = [x.strip().lower() for x in args.langs.split(",") if x.strip()]
    precisions = [x.strip().lower() for x in args.precision.split(",") if x.strip()]
    try:
        builder.build_all(
            out_root=args.out,
            folder_id=args.folder_id,
            rvc_model=args.rvc_model,
            rvc_index=args.rvc_index,
            avatar=args.avatar,
            portrait=args.portrait,
            extra_readme=args.extra_readme,
            name=args.name,
            author=args.author,
            voice=args.voice,
            version=args.version,
            web=args.web,
            langs=langs,
            precisions=precisions,
            make_zip=not args.no_zip,
            overwrite=args.overwrite,
            use_knn=not args.no_knn,
            knn_ratio=args.knn_ratio,
            protect=args.protect,
            log=print,
        )
        return 0
    except downloader.LicenseNotAccepted as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print("可先运行: python cli.py download-models --show-notice --accept-utai-license", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"构建失败: {exc}", file=sys.stderr)
        return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="RVC → OpenUtau DiffSinger 音库构建器")
    sub = ap.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-models", help="查看 Utai 协议并在线下载 score2cv_768.onnx")
    p_dl.add_argument("--show-notice", action="store_true", help="打印完整的 UtaiSynthesizer 声明")
    p_dl.add_argument("--accept-utai-license", action="store_true", help="确认已阅读并同意 UtaiSynthesizer 协议")
    p_dl.add_argument("--force", action="store_true", help="强制重新下载")
    p_dl.set_defaults(func=cmd_download)

    p_b = sub.add_parser("build", help="构建音库（FP32 以及可选的 FP16 / INT8）")
    p_b.add_argument("--out", default=builder.DEFAULT_OUTPUT_ROOT, help="输出根目录")
    p_b.add_argument("--folder-id", default="", help="音库文件夹 ID（默认由名称生成）")
    p_b.add_argument("--rvc-model", "--rvc-onnx", dest="rvc_model", required=True,
                     help="RVC 模型文件（标准 .pth，或已转换的 .onnx）")
    p_b.add_argument("--rvc-index", default="",
                     help="RVC KNN 索引（标准 .index，或已提取的 .npy）")
    p_b.add_argument("--avatar", default="", help="头像图片（可选）")
    p_b.add_argument("--portrait", default="", help="立绘图片（可选）")
    p_b.add_argument("--extra-readme", default="", help="随音库附带的说明/条款文件（可选，原样复制）")
    p_b.add_argument("--name", required=True, help="音库显示名称")
    p_b.add_argument("--author", default="RVC wrapper (no training)")
    p_b.add_argument("--voice", default="")
    p_b.add_argument("--version", default="1.0")
    p_b.add_argument("--web", default="https://github.com/openutau/OpenUtau")
    p_b.add_argument("--langs", default="ja,zh,en,es,fr,de,ko", help="语言，逗号分隔: ja,zh,en,es,fr,de,ko")
    p_b.add_argument("--precision", default="fp32,fp16,int8", help="精度，逗号分隔: fp32,fp16,int8")
    p_b.add_argument("--no-knn", action="store_true", help="不使用 KNN 索引")
    p_b.add_argument("--knn-ratio", type=float, default=0.75)
    p_b.add_argument("--protect", type=float, default=0.33)
    p_b.add_argument("--no-zip", action="store_true", help="不打包 zip")
    p_b.add_argument("--overwrite", action="store_true", help="覆盖已有输出目录和 zip")
    p_b.set_defaults(func=cmd_build)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())