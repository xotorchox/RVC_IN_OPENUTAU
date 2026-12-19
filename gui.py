#!/usr/bin/env python3
"""Tkinter GUI for building OpenUtau DiffSinger-compatible voicebanks from RVC models."""
import contextlib
import os
import queue
import sys
import threading
import traceback

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rvc_voicebank import builder, downloader  # noqa: E402

LANG_CHOICES = [
    ("ja", "日语"),
    ("zh", "中文"),
    ("en", "英语"),
    ("es", "西班牙语"),
    ("fr", "法语"),
    ("de", "德语"),
    ("ko", "韩语"),
]


class TextRedirector:
    def __init__(self, callback):
        self.callback = callback
        self.buf = ""

    def write(self, s):
        if not s:
            return len(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.callback(line.rstrip())
        return len(s)

    def flush(self):
        if self.buf.strip():
            self.callback(self.buf.rstrip())
        self.buf = ""

    def isatty(self):
        return False


class LicenseDialog(tk.Toplevel):
    def __init__(self, parent, notice_text, notice_path):
        super().__init__(parent)
        self.title("UtaiSynthesizer 协议声明")
        self.geometry("780x620")
        self.minsize(620, 460)
        self.transient(parent)
        self.grab_set()
        self.result = False

        top = ttk.Frame(self, padding=12)
        top.pack(fill="both", expand=True)

        ttk.Label(
            top,
            text=(
                "下载模型前请先阅读 UtaiSynthesizer 的第三方协议声明。\n"
                "模型只会在线下载到本项目的 models/utai/ 文件夹内，不会随仓库打包。"
            ),
            justify="left",
        ).pack(anchor="w")

        ttk.Label(top, text=f"协议文件：{notice_path}", foreground="#555").pack(anchor="w", pady=(6, 4))

        txt = scrolledtext.ScrolledText(top, wrap="word", height=20)
        txt.pack(fill="both", expand=True, pady=(4, 8))
        txt.insert("1.0", notice_text)
        txt.configure(state="disabled")

        self.var = tk.BooleanVar(value=False)
        chk = ttk.Checkbutton(
            top,
            text="我已阅读并同意上述 UtaiSynthesizer 协议声明",
            variable=self.var,
            command=self._update_ok,
        )
        chk.pack(anchor="w", pady=(0, 8))

        btns = ttk.Frame(top)
        btns.pack(fill="x")
        ttk.Button(btns, text="取消", command=self._cancel).pack(side="right")
        self.ok_btn = ttk.Button(btns, text="同意并继续", command=self._accept, state="disabled")
        self.ok_btn.pack(side="right", padx=(0, 8))

        self.protocol("WM_DELETE_WINDOW", self._cancel)

    def _update_ok(self):
        self.ok_btn.configure(state="normal" if self.var.get() else "disabled")

    def _accept(self):
        if not self.var.get():
            return
        self.result = True
        self.destroy()

    def _cancel(self):
        self.result = False
        self.destroy()


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("RVC → OpenUtau 音库构建器")
        self.root.geometry("960x860")
        self.root.minsize(860, 760)

        self.q = queue.Queue()
        self.building = False
        self.downloading = False
        self.last_result = None

        self._build_ui()
        self.refresh_utai_status()
        self.root.after(100, self.poll_queue)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------------- UI ----------------
    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        # 1. Utai model
        f1 = ttk.LabelFrame(outer, text="1. Utai 模型（仅在线下载，需先同意协议）", padding=8)
        f1.pack(fill="x", pady=(0, 8))
        self.utai_status_var = tk.StringVar(value="检查中...")
        ttk.Label(f1, textvariable=self.utai_status_var, wraplength=900, justify="left").pack(anchor="w")
        row = ttk.Frame(f1)
        row.pack(fill="x", pady=(6, 2))
        self.btn_download = ttk.Button(row, text="查看 Utai 协议并下载模型", command=self.on_download_clicked)
        self.btn_download.pack(side="left")
        self.dl_pb = ttk.Progressbar(row, mode="determinate", maximum=100, length=360)
        self.dl_pb.pack(side="left", padx=(12, 8))
        self.dl_label_var = tk.StringVar(value="")
        ttk.Label(row, textvariable=self.dl_label_var).pack(side="left")

        # 2. RVC model files
        f2 = ttk.LabelFrame(outer, text="2. RVC 模型文件（在 GUI 或 CLI 中选择；模型不随仓库打包）", padding=8)
        f2.pack(fill="x", pady=(0, 8))
        f2.columnconfigure(1, weight=1)
        self.rvc_model_var = tk.StringVar()
        self.rvc_index_var = tk.StringVar()
        self.avatar_var = tk.StringVar()
        self.portrait_var = tk.StringVar()
        self.readme_var = tk.StringVar()
        self.use_knn_var = tk.BooleanVar(value=True)

        self._add_file_row(f2, 0, "RVC 模型 (.pth / .onnx) *", self.rvc_model_var, self._browse_model)
        self._add_file_row(f2, 1, "KNN 索引 (.index / .npy)", self.rvc_index_var, self._browse_index)
        ttk.Checkbutton(f2, text="使用 KNN 索引", variable=self.use_knn_var).grid(
            row=2, column=1, sticky="w", padx=(110, 0)
        )
        self._add_file_row(f2, 3, "头像图片（可选）", self.avatar_var, self._browse_avatar)
        self._add_file_row(f2, 4, "立绘图片（可选）", self.portrait_var, self._browse_portrait)
        self._add_file_row(f2, 5, "条款/README（可选，原样复制）", self.readme_var, self._browse_readme)

        # 3. Metadata
        f3 = ttk.LabelFrame(outer, text="3. 音库信息", padding=8)
        f3.pack(fill="x", pady=(0, 8))
        self.name_var = tk.StringVar(value="RVC Voicebank")
        self.author_var = tk.StringVar(value="RVC wrapper (no training)")
        self.voice_var = tk.StringVar()
        self.version_var = tk.StringVar(value="1.0")
        self.web_var = tk.StringVar(value="https://github.com/openutau/OpenUtau")
        self.folder_id_var = tk.StringVar(value="RVC_Voicebank")

        fields = [
            ("音库名称 *", self.name_var, "作者 author", self.author_var),
            ("音色 voice（可选）", self.voice_var, "版本 version", self.version_var),
            ("网站 web（可选）", self.web_var, "输出文件夹 ID", self.folder_id_var),
        ]
        for r, (l1, v1, l2, v2) in enumerate(fields):
            ttk.Label(f3, text=l1).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(f3, textvariable=v1, width=32).grid(row=r, column=1, sticky="ew", padx=(4, 14), pady=3)
            ttk.Label(f3, text=l2).grid(row=r, column=2, sticky="w", pady=3)
            ttk.Entry(f3, textvariable=v2, width=32).grid(row=r, column=3, sticky="ew", padx=4, pady=3)
        f3.columnconfigure(1, weight=1)
        f3.columnconfigure(3, weight=1)

        # 4. Languages
        f4 = ttk.LabelFrame(outer, text="4. 语言（可选；至少选一种）", padding=8)
        f4.pack(fill="x", pady=(0, 8))
        self.lang_vars = {}
        langs_row = ttk.Frame(f4)
        langs_row.pack(fill="x")
        for code, label in LANG_CHOICES:
            var = tk.BooleanVar(value=True)
            self.lang_vars[code] = var
            ttk.Checkbutton(langs_row, text=label, variable=var).pack(side="left", padx=(0, 12))
        ttk.Button(langs_row, text="全选", command=self._select_all_langs).pack(side="right")
        ttk.Button(langs_row, text="清空", command=self._clear_all_langs).pack(side="right", padx=(0, 6))
        ttk.Label(
            f4,
            text="提示：OpenUtau 的默认音素器会按勾选语言自动设置，也可在 OpenUtau 内手动切换。",
            foreground="#555",
        ).pack(anchor="w", pady=(4, 0))

        # 5. Precision & output
        f5 = ttk.LabelFrame(outer, text="5. 量化、打包与输出", padding=8)
        f5.pack(fill="x", pady=(0, 8))
        p_row = ttk.Frame(f5)
        p_row.pack(fill="x")
        self.fp16_var = tk.BooleanVar(value=True)
        self.int8_var = tk.BooleanVar(value=True)
        self.zip_var = tk.BooleanVar(value=True)
        self.overwrite_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(p_row, text="生成 FP16 版本", variable=self.fp16_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(p_row, text="生成 INT8 版本", variable=self.int8_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(p_row, text="构建后打包 zip", variable=self.zip_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(p_row, text="覆盖已有输出", variable=self.overwrite_var).pack(side="left")
        ttk.Label(f5, text="FP32 始终会生成；FP16 / INT8 按勾选额外生成。", foreground="#555").pack(
            anchor="w", pady=(4, 4)
        )
        out_row = ttk.Frame(f5)
        out_row.pack(fill="x")
        ttk.Label(out_row, text="输出根目录").pack(side="left")
        self.out_root_var = tk.StringVar(value=builder.DEFAULT_OUTPUT_ROOT)
        ttk.Entry(out_row, textvariable=self.out_root_var).pack(side="left", fill="x", expand=True, padx=(8, 6))
        ttk.Button(out_row, text="浏览...", command=self._browse_out_root).pack(side="left")

        # Action row
        act = ttk.Frame(outer)
        act.pack(fill="x", pady=(0, 6))
        self.btn_build = ttk.Button(act, text="开始构建", command=self.on_build_clicked)
        self.btn_build.pack(side="left")
        self.btn_open_out = ttk.Button(act, text="打开输出目录", command=self.open_output_dir, state="disabled")
        self.btn_open_out.pack(side="left", padx=(8, 0))
        self.build_pb = ttk.Progressbar(act, mode="indeterminate", length=220)
        self.build_pb.pack(side="left", padx=(16, 8))
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(act, textvariable=self.status_var).pack(side="left")

        # Log
        self.log_text = scrolledtext.ScrolledText(outer, height=14, wrap="word", state="disabled")
        self.log_text.pack(fill="both", expand=True)

    def _add_file_row(self, parent, row, label, var, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=(8, 6), pady=2)
        ttk.Button(parent, text="浏览...", command=command).grid(row=row, column=2, sticky="e", pady=2)

    # ---------------- helpers ----------------
    def append_log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", str(msg) + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def poll_queue(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "log":
                    self.append_log(item[1])
                elif kind == "dl_progress":
                    _, done, total = item
                    if total:
                        pct = min(100.0, done * 100.0 / total)
                        self.dl_pb["value"] = pct
                        self.dl_label_var.set(f"{pct:.0f}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)")
                    else:
                        self.dl_label_var.set(f"{done / 1e6:.1f} MB")
                elif kind == "dl_finished":
                    _, ok, err = item
                    self.downloading = False
                    self.btn_download.configure(state="normal")
                    if ok:
                        self.dl_pb["value"] = 100
                        self.dl_label_var.set("完成")
                        self.status_var.set("模型下载完成")
                    else:
                        self.dl_label_var.set("失败")
                        self.status_var.set("下载失败")
                        messagebox.showerror("下载失败", err, parent=self.root)
                    self.refresh_utai_status()
                elif kind == "build_finished":
                    _, ok, payload = item
                    self.building = False
                    self.btn_build.configure(state="normal")
                    self.build_pb.stop()
                    if ok:
                        self.last_result = payload
                        self.btn_open_out.configure(state="normal")
                        self.status_var.set("构建完成")
                        zips = payload.get("zips", {})
                        msg = "构建完成。\n输出目录：" + str(payload.get("base_dir", ""))
                        if zips:
                            msg += "\n已打包：\n" + "\n".join(os.path.basename(z) for z in zips.values())
                        messagebox.showinfo("完成", msg, parent=self.root)
                    else:
                        self.status_var.set("构建失败")
                        messagebox.showerror("构建失败", payload, parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_queue)

    def refresh_utai_status(self):
        accepted = downloader.is_accepted()
        ready = downloader.is_model_ready(verify=False)
        if accepted and ready:
            self.utai_status_var.set(
                f"已就绪：已同意 Utai 协议，模型已存在（{downloader.SCORE2CV_PATH}），无需重新下载。"
            )
            self.btn_download.configure(text="查看协议 / 重新下载模型")
        elif accepted and not ready:
            self.utai_status_var.set(
                "已同意 Utai 协议，但模型尚未下载。点击右侧按钮在线下载（保存到 models/utai/auxiliary/）。"
            )
            self.btn_download.configure(text="下载 Utai 模型")
        elif not accepted and ready:
            self.utai_status_var.set(
                "检测到已有模型文件，但尚未记录同意 Utai 协议；点击按钮阅读并同意后即可直接使用，无需重新下载。"
            )
            self.btn_download.configure(text="查看并同意 Utai 协议")
        else:
            self.utai_status_var.set(
                "未就绪：需要先查看并同意 Utai 协议，再在线下载 score2cv_768.onnx 到项目 models/utai/ 文件夹。"
            )
            self.btn_download.configure(text="查看 Utai 协议并下载模型")

    def _select_all_langs(self):
        for v in self.lang_vars.values():
            v.set(True)

    def _clear_all_langs(self):
        for v in self.lang_vars.values():
            v.set(False)

    # ---------------- file pickers ----------------
    def _browse_model(self):
        p = filedialog.askopenfilename(
            title="选择 RVC 模型（标准 .pth，或已转换的 .onnx）",
            filetypes=[
                ("RVC 模型", "*.pth *.onnx"),
                ("RVC PyTorch 模型", "*.pth"),
                ("RVC ONNX 模型", "*.onnx"),
                ("所有文件", "*.*"),
            ],
        )
        if not p:
            return
        self.rvc_model_var.set(p)
        stem, ext = os.path.splitext(p)
        ext = ext.lower()
        if not self.rvc_index_var.get():
            for candidate in (stem + ".index", stem + ".npy"):
                if os.path.isfile(candidate):
                    self.rvc_index_var.set(candidate)
                    break
            else:
                # 同目录只有一个 .index / .npy 时顺手选中（常见于 pth 与 index 不同名）
                try:
                    folder = os.path.dirname(p)
                    candidates = [
                        os.path.join(folder, f)
                        for f in os.listdir(folder)
                        if f.lower().endswith((".index", ".npy"))
                    ]
                    if len(candidates) == 1:
                        self.rvc_index_var.set(candidates[0])
                except OSError:
                    pass
        if not self.avatar_var.get():
            for avatar_name in (stem + ".avatar.jpg", stem + ".avatar.png", stem + ".jpg", stem + ".png"):
                if os.path.isfile(avatar_name):
                    self.avatar_var.set(avatar_name)
                    break

    def _browse_index(self):
        p = filedialog.askopenfilename(
            title="选择 RVC KNN 索引（标准 .index，或已提取的 .npy）",
            filetypes=[
                ("RVC KNN 索引", "*.index *.npy"),
                ("FAISS 索引", "*.index"),
                ("NumPy 索引", "*.npy"),
                ("所有文件", "*.*"),
            ],
        )
        if p:
            self.rvc_index_var.set(p)

    def _browse_avatar(self):
        p = filedialog.askopenfilename(
            title="选择头像图片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.webp *.bmp"), ("所有文件", "*.*")],
        )
        if p:
            self.avatar_var.set(p)

    def _browse_portrait(self):
        p = filedialog.askopenfilename(
            title="选择立绘图片",
            filetypes=[("图片", "*.png *.jpg *.jpeg *.webp *.bmp"), ("所有文件", "*.*")],
        )
        if p:
            self.portrait_var.set(p)

    def _browse_readme(self):
        p = filedialog.askopenfilename(
            title="选择使用条款/README（原样复制）",
            filetypes=[("文本", "*.txt *.md"), ("所有文件", "*.*")],
        )
        if p:
            self.readme_var.set(p)

    def _browse_out_root(self):
        p = filedialog.askdirectory(title="选择输出根目录", initialdir=self.out_root_var.get() or ROOT)
        if p:
            self.out_root_var.set(p)

    # ---------------- Utai model ----------------
    def on_download_clicked(self):
        if self.downloading:
            return
        if not downloader.is_accepted():
            dlg = LicenseDialog(self.root, downloader.read_notice(), str(downloader.NOTICE_PATH))
            self.root.wait_window(dlg)
            if not dlg.result:
                return
            downloader.accept_license()
            self.append_log("已记录同意 UtaiSynthesizer 协议（NOTICE-UtaiSynthesizer.md）。")
            self.refresh_utai_status()
            if downloader.is_model_ready(verify=False):
                self.append_log("模型文件已存在，跳过下载。")
                return
            self.start_download(force=False)
            return

        # already accepted
        if downloader.is_model_ready(verify=False):
            if not messagebox.askyesno(
                "重新下载模型",
                "模型已存在且已同意协议，通常不需要重新下载。\n是否强制重新下载 score2cv_768.onnx？",
                parent=self.root,
            ):
                return
            self.start_download(force=True)
        else:
            self.start_download(force=False)

    def start_download(self, force=False):
        if self.downloading:
            return
        if not downloader.is_accepted():
            messagebox.showwarning("需要同意协议", "请先查看并同意 UtaiSynthesizer 协议。", parent=self.root)
            return
        self.downloading = True
        self.btn_download.configure(state="disabled")
        self.dl_pb["value"] = 0
        self.dl_label_var.set("准备下载...")
        self.status_var.set("正在下载 Utai 模型...")
        self.append_log("准备在线下载 score2cv_768.onnx（保存到 models/utai/auxiliary/）。")

        def worker():
            try:
                downloader.download_score2cv(
                    progress=lambda d, t: self.q.put(("dl_progress", d, t)),
                    log=lambda m: self.q.put(("log", m)),
                    force=force,
                )
                self.q.put(("dl_finished", True, ""))
            except Exception as exc:
                self.q.put(("log", f"下载异常: {exc}"))
                self.q.put(("dl_finished", False, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    # ---------------- Build ----------------
    def validate_build(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("缺少信息", "请填写音库名称。", parent=self.root)
            return None
        rvc_model = self.rvc_model_var.get().strip()
        if not rvc_model or not os.path.isfile(rvc_model):
            messagebox.showwarning("缺少模型", "请选择有效的 RVC .pth 模型文件（也可以是已转换的 .onnx）。", parent=self.root)
            return None
        if os.path.splitext(rvc_model)[1].lower() not in (".pth", ".onnx"):
            messagebox.showwarning("模型格式不对", "RVC 模型需要是标准 .pth 文件（也支持已转换的 .onnx）。", parent=self.root)
            return None
        rvc_index = self.rvc_index_var.get().strip()
        use_knn = self.use_knn_var.get()
        if use_knn and (not rvc_index or not os.path.isfile(rvc_index)):
            messagebox.showwarning("缺少索引", "启用 KNN 时需要选择有效的 RVC .index 索引文件（也支持 .npy）。", parent=self.root)
            return None
        if use_knn and os.path.splitext(rvc_index)[1].lower() not in (".index", ".npy"):
            messagebox.showwarning("索引格式不对", "KNN 索引需要是标准 .index 文件（也支持 .npy）。", parent=self.root)
            return None
        langs = [code for code, var in self.lang_vars.items() if var.get()]
        if not langs:
            messagebox.showwarning("缺少语言", "至少勾选一种语言。", parent=self.root)
            return None
        if not downloader.is_accepted():
            messagebox.showwarning(
                "需要先同意协议",
                "请先点击上方“查看 Utai 协议并下载模型”，阅读并同意 UtaiSynthesizer 协议。",
                parent=self.root,
            )
            return None
        if not downloader.is_model_ready(verify=False):
            if not messagebox.askyesno(
                "需要下载模型",
                "Utai 模型尚未下载，构建时会自动在线下载 score2cv_768.onnx（约 181 MB）。\n是否继续？",
                parent=self.root,
            ):
                return None

        out_root = os.path.abspath(self.out_root_var.get().strip() or builder.DEFAULT_OUTPUT_ROOT)
        folder_id = builder.sanitize_folder_id(self.folder_id_var.get().strip() or name)
        precisions = ["fp32"]
        if self.fp16_var.get():
            precisions.append("fp16")
        if self.int8_var.get():
            precisions.append("int8")
        overwrite = self.overwrite_var.get()
        targets = [os.path.join(out_root, folder_id)]
        if "fp16" in precisions:
            targets.append(targets[0] + "_FP16")
        if "int8" in precisions:
            targets.append(targets[0] + "_INT8")
        if not overwrite:
            existing = [p for p in targets if os.path.exists(p)]
            if existing:
                messagebox.showwarning(
                    "输出已存在",
                    "以下目录已存在：\n" + "\n".join(existing) + "\n\n请勾选“覆盖已有输出”或更换音库文件夹 ID / 输出目录。",
                    parent=self.root,
                )
                return None

        return dict(
            out_root=out_root,
            folder_id=folder_id,
            rvc_model=rvc_model,
            rvc_index=rvc_index if use_knn else "",
            avatar=self.avatar_var.get().strip(),
            portrait=self.portrait_var.get().strip(),
            extra_readme=self.readme_var.get().strip(),
            name=name,
            author=self.author_var.get().strip(),
            voice=self.voice_var.get().strip(),
            version=self.version_var.get().strip(),
            web=self.web_var.get().strip(),
            langs=langs,
            precisions=precisions,
            make_zip=self.zip_var.get(),
            overwrite=overwrite,
            use_knn=use_knn,
        )

    def on_build_clicked(self):
        if self.building:
            return
        kwargs = self.validate_build()
        if kwargs is None:
            return
        self.building = True
        self.btn_build.configure(state="disabled")
        self.btn_open_out.configure(state="disabled")
        self.build_pb.start(12)
        self.status_var.set("正在构建...")
        self.append_log("")
        self.append_log("开始构建音库...")

        def worker():
            stream = TextRedirector(lambda m: self.q.put(("log", m)))
            try:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    res = builder.build_all(log=lambda m: self.q.put(("log", m)), **kwargs)
                stream.flush()
                self.q.put(("build_finished", True, res))
            except Exception as exc:
                traceback.print_exc()
                stream.flush()
                self.q.put(("build_finished", False, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def open_output_dir(self):
        out_root = os.path.abspath(self.out_root_var.get().strip() or builder.DEFAULT_OUTPUT_ROOT)
        try:
            os.makedirs(out_root, exist_ok=True)
            os.startfile(out_root)  # Windows explorer
        except Exception as exc:
            messagebox.showerror("无法打开目录", str(exc), parent=self.root)

    def on_close(self):
        if self.building or self.downloading:
            if not messagebox.askyesno("任务进行中", "当前仍有任务在运行，确定退出吗？", parent=self.root):
                return
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()