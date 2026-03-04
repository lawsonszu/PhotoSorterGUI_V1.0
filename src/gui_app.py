import sys
import threading
import queue
import traceback
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# 你的核心脚本
import test1


def resource_path(rel: str) -> Path:
    """
    兼容 PyInstaller 打包后的资源路径：
    - 开发时：rel 相对当前文件
    - 打包后：rel 相对 sys._MEIPASS
    """
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return (base / rel).resolve()


def user_models_dir() -> Path:
    # 模型缺失时下载到用户目录（可写），避免打包目录不可写
    d = Path.home() / ".photo_sorter_models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_models():
    # 优先用“随程序带的 models/”，没有再下载到用户目录
    bundled_task = resource_path("models/face_landmarker.task")
    bundled_yunet = resource_path("models/face_detection_yunet_2023mar.onnx")

    if bundled_task.exists():
        task_path = bundled_task
    else:
        task_path = test1.ensure_task_model(user_models_dir() / "face_landmarker.task")

    if bundled_yunet.exists():
        yunet_path = bundled_yunet
    else:
        yunet_path = test1.ensure_yunet_model(user_models_dir() / "face_detection_yunet_2023mar.onnx")

    return task_path, yunet_path


def process_folder(
    input_path: Path,
    output_dir: Path,
    ear_threshold: float,
    min_face_size: float,
    max_faces: int,
    crop_scale: float,
    landmark_min_crop_size: int,
    save_annotated: bool,
    progress_cb,
    log_cb,
):
    """
    复用 test1.py 的主流程：
    iter_images -> ensure_raw_support -> ensure_output_structure -> create detectors
    -> for each image: analyze_image + copy_to_category + (optional) annotate_image
    -> write_csv
    """
    test1.ensure_dependencies()  # 依赖检查:contentReference[oaicite:6]{index=6}

    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if not input_path.exists():
        raise SystemExit(f"输入路径不存在：{input_path}")

    exclude_dirs = [output_dir] if input_path.is_dir() else []
    image_paths = test1.iter_images(input_path, exclude_dirs=exclude_dirs)  #:contentReference[oaicite:7]{index=7}
    if not image_paths:
        raise SystemExit("没找到支持的图片（JPG/PNG/RW2 等）。")

    test1.ensure_raw_support(image_paths)  # RW2 需要 rawpy:contentReference[oaicite:8]{index=8}
    test1.ensure_output_structure(output_dir)  # 创建 4 类目录:contentReference[oaicite:9]{index=9}:contentReference[oaicite:10]{index=10}

    task_model_path, yunet_model_path = resolve_models()

    # create_face_candidate_detector(args) 需要一组参数，我们用 test1.py 里 parse_args 的默认值
    # 这些默认值在 parse_args 里能看到：yunet阈值、haar参数、crop参数等:contentReference[oaicite:11]{index=11}
    args = SimpleNamespace(
        yunet_model_path=yunet_model_path,
        yunet_score_threshold=0.6,
        yunet_nms_threshold=0.3,
        yunet_top_k=5000,
        cascade_scale_factor=1.05,
        cascade_min_neighbors=3,
        cascade_min_size=20,
        max_candidates=20,
        max_faces=max_faces,
        model_path=task_model_path,
        ear_threshold=ear_threshold,
        min_face_size=min_face_size,
        crop_scale=crop_scale,
        landmark_min_crop_size=landmark_min_crop_size,
        save_annotated=save_annotated,
        output_dir=output_dir,
        input_path=input_path,
    )

    face_candidate_detector = test1.create_face_candidate_detector(args)  #:contentReference[oaicite:12]{index=12}
    detector = test1.create_detector(
        max_faces=max(args.max_faces, test1.CENTER_PRIORITY_FACE_COUNT),
        model_path=args.model_path,
    )  #:contentReference[oaicite:13]{index=13}:contentReference[oaicite:14]{index=14}

    results = []
    counts = {"no_face": 0, "face_no_eye": 0, "closed_eye": 0, "normal_face": 0}

    try:
        total = len(image_paths)
        for i, image_path in enumerate(image_paths, start=1):
            result = test1.analyze_image(
                image_path=image_path,
                face_candidate_detector=face_candidate_detector,
                detector=detector,
                max_faces=args.max_faces,
                ear_threshold=args.ear_threshold,
                min_face_size=args.min_face_size,
                crop_scale=args.crop_scale,
                landmark_min_crop_size=args.landmark_min_crop_size,
            )  #:contentReference[oaicite:15]{index=15}

            results.append(result)
            counts[result.status] = counts.get(result.status, 0) + 1

            dest = test1.copy_to_category(
                image_path=image_path,
                input_root=input_path,
                output_dir=output_dir,
                status=result.status,
            )  #:contentReference[oaicite:16]{index=16}

            if save_annotated:
                annotated_root = output_dir / "_annotated" / result.status
                rel = test1.get_relative_image_path(image_path, input_path).with_suffix(".jpg")
                test1.annotate_image(image_path, result, annotated_root / rel.parent)  #:contentReference[oaicite:17]{index=17}

            # RW2 复核图：test1.py 的 main 里对 RW2 额外输出 _rw2_review:contentReference[oaicite:18]{index=18}
            if image_path.suffix.lower() in test1.RAW_IMAGE_EXTENSIONS:
                rw2_review_root = output_dir / "_rw2_review" / result.status
                rel = test1.get_relative_image_path(image_path, input_path).with_suffix(".jpg")
                test1.annotate_image(image_path, result, rw2_review_root / rel.parent)

            progress_cb(i, total, counts)
            log_cb(f"[{i}/{total}] {result.status} -> {dest}")

    finally:
        detector.close()

    csv_path = test1.write_csv(results, output_dir)  #:contentReference[oaicite:19]{index=19}
    return csv_path, counts


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("照片筛选工具（闭眼/无脸分类）")
        self.geometry("820x520")

        self.q = queue.Queue()
        self.worker = None

        # --- UI variables ---
        self.in_var = tk.StringVar()
        self.out_var = tk.StringVar(value=str(Path("eye_review_output").resolve()))
        self.save_anno_var = tk.BooleanVar(value=True)

        # 参数默认值来自 test1.py 的 parse_args:contentReference[oaicite:20]{index=20}:contentReference[oaicite:21]{index=21}
        self.ear_var = tk.StringVar(value="0.18")
        self.min_face_var = tk.StringVar(value="0.0025")
        self.max_faces_var = tk.StringVar(value="12")
        self.crop_scale_var = tk.StringVar(value="2.5")
        self.min_crop_var = tk.StringVar(value="256")

        self._build_ui()
        self.after(100, self._poll_queue)

    def _build_ui(self):
        pad = 10
        frm = ttk.Frame(self, padding=pad)
        frm.pack(fill="both", expand=True)

        # Input
        row = ttk.Frame(frm)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="输入文件夹：", width=12).pack(side="left")
        ttk.Entry(row, textvariable=self.in_var).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="选择…", command=self.pick_input).pack(side="left", padx=6)

        # Output
        row = ttk.Frame(frm)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="输出文件夹：", width=12).pack(side="left")
        ttk.Entry(row, textvariable=self.out_var).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="选择…", command=self.pick_output).pack(side="left", padx=6)

        # Params
        params = ttk.LabelFrame(frm, text="参数（一般不用动，默认就能跑）", padding=pad)
        params.pack(fill="x", pady=8)

        grid = ttk.Frame(params)
        grid.pack(fill="x")

        def add_param(r, c, label, var):
            box = ttk.Frame(grid)
            box.grid(row=r, column=c, padx=8, pady=4, sticky="ew")
            ttk.Label(box, text=label, width=16).pack(side="left")
            ttk.Entry(box, textvariable=var, width=10).pack(side="left")

        add_param(0, 0, "EAR 阈值：", self.ear_var)
        add_param(0, 1, "最小人脸占比：", self.min_face_var)
        add_param(0, 2, "最大脸数：", self.max_faces_var)

        add_param(1, 0, "裁剪扩框倍数：", self.crop_scale_var)
        add_param(1, 1, "关键点最小裁剪：", self.min_crop_var)

        ttk.Checkbutton(params, text="保存标注图（_annotated/）", variable=self.save_anno_var).pack(anchor="w", pady=4)

        # Buttons + progress
        bar = ttk.Frame(frm)
        bar.pack(fill="x", pady=6)
        self.start_btn = ttk.Button(bar, text="开始处理", command=self.start)
        self.start_btn.pack(side="left")
        self.prog = ttk.Progressbar(bar, mode="determinate")
        self.prog.pack(side="left", fill="x", expand=True, padx=10)
        self.status_lbl = ttk.Label(bar, text="就绪")
        self.status_lbl.pack(side="left")

        # Log
        log_frame = ttk.LabelFrame(frm, text="日志", padding=pad)
        log_frame.pack(fill="both", expand=True)
        self.log = tk.Text(log_frame, height=12)
        self.log.pack(fill="both", expand=True)

    def pick_input(self):
        p = filedialog.askdirectory(title="选择输入文件夹")
        if p:
            self.in_var.set(p)

    def pick_output(self):
        p = filedialog.askdirectory(title="选择输出文件夹")
        if p:
            self.out_var.set(p)

    def log_line(self, s: str):
        self.log.insert("end", s + "\n")
        self.log.see("end")

    def start(self):
        if self.worker and self.worker.is_alive():
            return

        in_path = self.in_var.get().strip()
        out_path = self.out_var.get().strip()
        if not in_path:
            messagebox.showwarning("提示", "请先选择输入文件夹。")
            return
        if not out_path:
            messagebox.showwarning("提示", "请先选择输出文件夹。")
            return

        # 解析参数（简单校验）
        try:
            ear = float(self.ear_var.get())
            min_face = float(self.min_face_var.get())
            max_faces = int(float(self.max_faces_var.get()))
            crop_scale = float(self.crop_scale_var.get())
            min_crop = int(float(self.min_crop_var.get()))
        except Exception:
            messagebox.showerror("参数错误", "参数格式不对：请填数字。")
            return

        self.log_line("开始处理…")
        self.start_btn.config(state="disabled")
        self.prog["value"] = 0
        self.status_lbl.config(text="运行中")

        def progress_cb(i, total, counts):
            self.q.put(("progress", i, total, counts))

        def log_cb(msg):
            self.q.put(("log", msg))

        def run():
            try:
                csv_path, counts = process_folder(
                    input_path=Path(in_path),
                    output_dir=Path(out_path),
                    ear_threshold=ear,
                    min_face_size=min_face,
                    max_faces=max_faces,
                    crop_scale=crop_scale,
                    landmark_min_crop_size=min_crop,
                    save_annotated=bool(self.save_anno_var.get()),
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                )
                self.q.put(("done", str(csv_path), counts))
            except Exception as e:
                tb = traceback.format_exc()
                self.q.put(("error", str(e), tb))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def _poll_queue(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "log":
                    self.log_line(item[1])
                elif kind == "progress":
                    i, total, counts = item[1], item[2], item[3]
                    self.prog["maximum"] = total
                    self.prog["value"] = i
                    self.status_lbl.config(
                        text=f"{i}/{total}  no_face={counts.get('no_face',0)}  face_no_eye={counts.get('face_no_eye',0)}  closed={counts.get('closed_eye',0)}  normal={counts.get('normal_face',0)}"
                    )
                elif kind == "done":
                    csv_path, counts = item[1], item[2]
                    self.start_btn.config(state="normal")
                    self.status_lbl.config(text="完成")
                    self.log_line(f"完成！CSV：{csv_path}")
                    self.log_line(f"统计：{counts}")
                    messagebox.showinfo("完成", f"处理完成！\nCSV：{csv_path}")
                elif kind == "error":
                    msg, tb = item[1], item[2]
                    self.start_btn.config(state="normal")
                    self.status_lbl.config(text="出错")
                    self.log_line("出错： " + msg)
                    self.log_line(tb)
                    messagebox.showerror("出错", msg)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)


if __name__ == "__main__":
    App().mainloop()