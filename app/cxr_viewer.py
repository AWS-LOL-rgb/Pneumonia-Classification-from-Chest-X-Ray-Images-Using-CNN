"""CXRNet Viewer — Ultra-lightweight, fast, zero-CSV Chest X-Ray binary classifier GUI."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
VENV_PY = ROOT_DIR / ".venv" / "Scripts" / "python.exe"

# Auto-relaunch inside the project's prebuilt CUDA .venv if opened with system Python
if __name__ == "__main__" and "--no-relaunch" not in sys.argv:
    try:
        import numpy  # noqa: F401
        from PIL import Image, ImageTk  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
            raise SystemExit(
                subprocess.call(
                    [str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:], "--no-relaunch"]
                )
            )
        raise

import numpy as np
from PIL import Image, ImageTk
import torch
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

MODEL_DIR = ROOT_DIR / ("Model" if (ROOT_DIR / "Model").exists() else "model")
SRC_DIR = MODEL_DIR / "src"
CKPT_PATH = MODEL_DIR / "checkpoint.pth"
DATASET_DIR = ROOT_DIR / ("Dataset" if (ROOT_DIR / "Dataset").exists() else "dataset")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import IMG_SIZE  # noqa: E402
from decoders import decode_any_radiograph, resize_unit_antialiased, trim_constant_borders  # noqa: E402
from models import build_model_v10  # noqa: E402
from preprocessing import normalize_unit_tensor  # noqa: E402

IMG_EXTS = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}

# Dark-slate palette
BG = "#0B1220"
PANEL = "#111B2E"
CANVAS_BG = "#070C16"
CARD = "#152238"
BORDER = "#243656"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
SKY = "#38BDF8"
TEAL = "#2DD4BF"
MINT = "#34D399"
MINT_BG = "#0C2D24"
CORAL = "#F87171"
CORAL_BG = "#35151B"
AMBER = "#F59E0B"
BTN_BG = "#1E2F4B"
BTN_HOVER = "#2A4166"


@dataclass(slots=True)
class PredResult:
    path: Path
    prediction: str
    prob: float
    threshold: float
    width: int
    height: int
    elapsed_ms: float
    error: str | None = None


def confidence_label(prob: float, threshold: float) -> str:
    dist = abs(prob - threshold)
    if dist >= 0.30:
        return "High"
    if dist >= 0.12:
        return "Medium"
    return "Low"


def list_images_in_folder(folder: Path) -> list[Path]:
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort(key=lambda p: p.name.lower())
    return files


def discover_dataset_presets(dataset_root: Path) -> list[tuple[str, Path]]:
    candidates = [
        ("External_Stanford (400)", dataset_root / "External_Stanford"),
        ("Test (All)", dataset_root / "Test"),
        ("Test / RSNA", dataset_root / "Test" / "RSNA"),
        ("Test / VinDr", dataset_root / "Test" / "VinDr"),
        ("Test / Dhaka", dataset_root / "Test" / "Dhaka"),
        ("Test / Guangzhou", dataset_root / "Test" / "Guangzhou"),
        ("Test / HWCMC", dataset_root / "Test" / "HWCMC"),
        ("Validation (All)", dataset_root / "Validation"),
        ("Train (All)", dataset_root / "Train"),
    ]
    return [(label, path) for label, path in candidates if path.exists()]


class CXREngine:
    """Fast batched PyTorch inference engine matching Model/predict.py exactly."""

    def __init__(self, ckpt_path: Path = CKPT_PATH) -> None:
        self.ckpt_path = ckpt_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: torch.nn.Module | None = None
        self.cfg: dict[str, Any] = {}
        self.stats: dict[str, Any] = {}
        self.temperature: float = 1.0
        self.threshold: float = 0.5
        self.param_count: int = 0
        self.batch_size: int = 16 if self.device.type == "cuda" else 4

    def load(self) -> None:
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        self.cfg = ckpt["config"]
        self.stats = ckpt["normalization"]
        self.temperature = float(ckpt["temperature"])
        self.threshold = float(ckpt["threshold"])

        model = build_model_v10(
            head_dropout=float(self.cfg.get("head_dropout", 0.35)),
            spatial_dropout=float(self.cfg.get("spatial_dropout", 0.10)),
        ).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        self.model = model
        self.param_count = sum(p.numel() for p in model.parameters())

    def _preprocess_one(self, image_path: Path) -> tuple[np.ndarray, int, int]:
        arr = decode_any_radiograph(image_path)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        trimmed, *_ = trim_constant_borders(arr)
        u8 = np.round(resize_unit_antialiased(trimmed, IMG_SIZE) * 255.0).clip(0, 255).astype(np.uint8)
        return u8, w, h

    @torch.inference_mode()
    def predict_batch(self, paths: list[Path]) -> list[PredResult]:
        if self.model is None:
            raise RuntimeError("Model not loaded yet.")
        t0 = time.perf_counter()

        valid_paths: list[Path] = []
        valid_arrays: list[np.ndarray] = []
        valid_dims: list[tuple[int, int]] = []
        results_by_idx: dict[int, PredResult] = {}

        for i, p in enumerate(paths):
            try:
                u8, w, h = self._preprocess_one(p)
                valid_paths.append(p)
                valid_arrays.append(u8)
                valid_dims.append((w, h))
            except Exception as exc:
                results_by_idx[i] = PredResult(
                    path=p,
                    prediction="Error",
                    prob=0.0,
                    threshold=self.threshold,
                    width=0,
                    height=0,
                    elapsed_ms=0.0,
                    error=str(exc),
                )

        if valid_arrays:
            batch_np = np.stack(valid_arrays, axis=0)
            xu = torch.from_numpy(batch_np).to(device=self.device, dtype=torch.float32).unsqueeze(1) / 255.0
            xn = normalize_unit_tensor(xu, self.cfg["preproc_mode"], self.stats)
            logits = self.model(xn).detach().cpu().numpy().reshape(-1)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits / self.temperature, -40.0, 40.0)))
            per_ms = (time.perf_counter() - t0) * 1000.0 / len(valid_paths)

            v_cursor = 0
            for i in range(len(paths)):
                if i in results_by_idx:
                    continue
                prob = float(probs[v_cursor])
                w, h = valid_dims[v_cursor]
                pred = "Pneumonia" if prob >= self.threshold else "Normal"
                results_by_idx[i] = PredResult(
                    path=valid_paths[v_cursor],
                    prediction=pred,
                    prob=prob,
                    threshold=self.threshold,
                    width=w,
                    height=h,
                    elapsed_ms=per_ms,
                )
                v_cursor += 1

        return [results_by_idx[i] for i in range(len(paths))]

    def predict_one(self, path: Path) -> PredResult:
        return self.predict_batch([path])[0]


class CXRViewerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("CXRNet Viewer — Chest X-Ray Classifier")
        self.geometry("1120x740")
        self.minsize(880, 600)
        self.configure(bg=BG)

        self.engine = CXREngine()
        self.model_ready = False
        self.events: queue.Queue[tuple[Any, ...]] = queue.Queue()

        self.all_results: list[PredResult] = []
        self.visible_indices: list[int] = []
        self.current_result: PredResult | None = None
        self.current_pil: Image.Image | None = None
        self.current_photo: ImageTk.PhotoImage | None = None
        self.current_display_path: Path | None = None

        self.filter_var = tk.StringVar(value="All")
        self.status_var = tk.StringVar(value="Loading model...")
        self.preset_map: dict[str, Path] = {}
        self.preset_var = tk.StringVar()

        self.scan_id = 0
        self.stop_event = threading.Event()
        self.scanning = False
        self.scan_total = 0
        self.scan_done = 0
        self.n_pneu = 0
        self.n_norm = 0
        self._resize_after: str | None = None

        self._configure_styles()
        self._build_ui()
        self._bind_events()

        threading.Thread(target=self._load_model_bg, daemon=True).start()
        self.after(40, self._poll_events)

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Dark.TCombobox",
            fieldbackground=CARD,
            background=BTN_BG,
            foreground=TEXT,
            arrowcolor=SKY,
            bordercolor=BORDER,
            selectbackground=BTN_HOVER,
            selectforeground=TEXT,
            padding=5,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", CARD)],
            foreground=[("readonly", TEXT)],
            selectbackground=[("readonly", CARD)],
            selectforeground=[("readonly", TEXT)],
        )
        self.option_add("*TCombobox*Listbox.background", CARD)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", SKY)
        self.option_add("*TCombobox*Listbox.selectForeground", "#0B1220")

    def _make_btn(self, parent: tk.Widget, text: str, command: Any, bg: str = BTN_BG, fg: str = TEXT, width: int | None = None) -> tk.Button:
        kw: dict[str, Any] = {
            "text": text,
            "command": command,
            "bg": bg,
            "fg": fg,
            "activebackground": BTN_HOVER,
            "activeforeground": TEXT,
            "relief": "flat",
            "bd": 0,
            "font": ("Segoe UI", 9, "bold"),
            "cursor": "hand2",
            "padx": 11,
            "pady": 6,
        }
        if width is not None:
            kw["width"] = width
        return tk.Button(parent, **kw)

    def _build_ui(self) -> None:
        # ── Top bar ──────────────────────────────────────────────────────────
        top = tk.Frame(self, bg=PANEL, height=58, highlightthickness=1, highlightbackground=BORDER)
        top.pack(fill="x", side="top")
        top.pack_propagate(False)

        left_top = tk.Frame(top, bg=PANEL)
        left_top.pack(side="left", padx=14)
        tk.Label(left_top, text="CXRNet", bg=PANEL, fg=SKY, font=("Segoe UI", 14, "bold")).pack(side="left")
        tk.Label(left_top, text=" Viewer", bg=PANEL, fg=TEXT, font=("Segoe UI", 14)).pack(side="left")

        self.status_pill = tk.Label(
            left_top,
            textvariable=self.status_var,
            bg=CARD,
            fg=AMBER,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
        )
        self.status_pill.pack(side="left", padx=14)

        right_top = tk.Frame(top, bg=PANEL)
        right_top.pack(side="right", padx=12)

        presets = discover_dataset_presets(DATASET_DIR)
        self.preset_map = dict(presets)
        preset_names = list(self.preset_map.keys())
        self.preset_combo = ttk.Combobox(
            right_top,
            textvariable=self.preset_var,
            values=preset_names,
            state="readonly",
            width=22,
            style="Dark.TCombobox",
            font=("Segoe UI", 9),
        )
        if preset_names:
            self.preset_var.set(preset_names[0])
        self.preset_combo.pack(side="left", padx=(0, 6))

        self.btn_run_preset = self._make_btn(right_top, "▶ Run", self._run_selected_preset, bg="#0284C7", fg=TEXT)
        self.btn_run_preset.pack(side="left", padx=3)

        self.btn_open_files = self._make_btn(right_top, "Open Image(s)", self._open_files)
        self.btn_open_files.pack(side="left", padx=3)

        self.btn_open_folder = self._make_btn(right_top, "Browse Folder", self._open_folder)
        self.btn_open_folder.pack(side="left", padx=3)

        self.btn_stop = self._make_btn(right_top, "■ Stop", self._stop_scan, bg="#3F1D24", fg=CORAL)
        self.btn_stop.pack(side="left", padx=(3, 0))
        self.btn_stop.configure(state="disabled")

        # ── Main body ────────────────────────────────────────────────────────
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        # Left sidebar
        sidebar = tk.Frame(body, bg=PANEL, width=280, highlightthickness=1, highlightbackground=BORDER)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        # Summary counters
        stats_frame = tk.Frame(sidebar, bg=PANEL, padx=10, pady=10)
        stats_frame.pack(fill="x")

        self.lbl_total = self._make_stat_box(stats_frame, "TOTAL", "0", SKY)
        self.lbl_pneu = self._make_stat_box(stats_frame, "PNEUMONIA", "0", CORAL)
        self.lbl_norm = self._make_stat_box(stats_frame, "NORMAL", "0", MINT)

        # Filter pills
        filter_row = tk.Frame(sidebar, bg=PANEL, padx=10, pady=4)
        filter_row.pack(fill="x")
        self.filter_btns: dict[str, tk.Button] = {}
        for label in ("All", "Pneumonia", "Normal"):
            btn = tk.Button(
                filter_row,
                text=label,
                command=lambda v=label: self._set_filter(v),
                relief="flat",
                bd=0,
                cursor="hand2",
                font=("Segoe UI", 9, "bold"),
                pady=4,
            )
            btn.pack(side="left", fill="x", expand=True, padx=2)
            self.filter_btns[label] = btn
        self._refresh_filter_styles()

        # Results listbox + scrollbar
        list_wrap = tk.Frame(sidebar, bg=PANEL, padx=10, pady=8)
        list_wrap.pack(fill="both", expand=True)

        scroll = tk.Scrollbar(list_wrap, orient="vertical", bg=CARD, troughcolor=PANEL)
        scroll.pack(side="right", fill="y")

        self.listbox = tk.Listbox(
            list_wrap,
            bg=CARD,
            fg=TEXT,
            selectbackground="#1E3A5F",
            selectforeground=TEXT,
            activestyle="none",
            borderwidth=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=("Consolas", 9),
            yscrollcommand=scroll.set,
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        scroll.configure(command=self.listbox.yview)

        # ── Center stage (image + result right underneath) ───────────────────
        center = tk.Frame(body, bg=BG, padx=16, pady=12)
        center.pack(side="left", fill="both", expand=True)

        # Image canvas
        self.img_canvas = tk.Canvas(
            center,
            bg=CANVAS_BG,
            highlightthickness=1,
            highlightbackground=BORDER,
            bd=0,
        )
        self.img_canvas.pack(fill="both", expand=True)

        # Verdict card directly beneath the image
        self.verdict_card = tk.Frame(
            center,
            bg=CARD,
            highlightthickness=1,
            highlightbackground=BORDER,
            padx=16,
            pady=12,
        )
        self.verdict_card.pack(fill="x", pady=(10, 0))

        top_verdict = tk.Frame(self.verdict_card, bg=CARD)
        top_verdict.pack(fill="x")

        self.lbl_verdict = tk.Label(
            top_verdict,
            text="SELECT AN IMAGE OR DATASET",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 20, "bold"),
        )
        self.lbl_verdict.pack(side="left")

        self.lbl_prob_text = tk.Label(
            top_verdict,
            text="",
            bg=CARD,
            fg=TEXT,
            font=("Segoe UI", 11, "bold"),
        )
        self.lbl_prob_text.pack(side="right")

        # Probability meter bar with threshold marker
        self.meter_canvas = tk.Canvas(
            self.verdict_card,
            height=18,
            bg=CARD,
            highlightthickness=0,
            bd=0,
        )
        self.meter_canvas.pack(fill="x", pady=(8, 6))

        # Concise one-line metadata footer
        self.lbl_meta = tk.Label(
            self.verdict_card,
            text="No image loaded  •  Supports PNG, JPG, JPEG, DICOM",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.lbl_meta.pack(fill="x")

        # Navigation bar
        nav = tk.Frame(center, bg=BG, pady=8)
        nav.pack(fill="x")

        self.btn_prev = self._make_btn(nav, "◀ Prev", lambda: self._step(-1), width=10)
        self.btn_prev.pack(side="left")

        self.lbl_index = tk.Label(
            nav,
            text="0 / 0",
            bg=BG,
            fg=MUTED,
            font=("Segoe UI", 10, "bold"),
        )
        self.lbl_index.pack(side="left", expand=True)

        self.btn_next = self._make_btn(nav, "Next ▶", lambda: self._step(1), width=10)
        self.btn_next.pack(side="right")

        self._draw_empty_canvas()
        self._draw_meter(None, 0.37)

    def _make_stat_box(self, parent: tk.Widget, title: str, val: str, color: str) -> tk.Label:
        box = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER, pady=6)
        box.pack(side="left", fill="x", expand=True, padx=2)
        tk.Label(box, text=title, bg=CARD, fg=MUTED, font=("Segoe UI", 7, "bold")).pack()
        lbl = tk.Label(box, text=val, bg=CARD, fg=color, font=("Segoe UI", 13, "bold"))
        lbl.pack()
        return lbl

    def _refresh_filter_styles(self) -> None:
        cur = self.filter_var.get()
        colors = {"All": SKY, "Pneumonia": CORAL, "Normal": MINT}
        for name, btn in self.filter_btns.items():
            if name == cur:
                btn.configure(bg=colors[name], fg="#0B1220")
            else:
                btn.configure(bg=CARD, fg=MUTED)

    def _bind_events(self) -> None:
        self.listbox.bind("<<ListboxSelect>>", self._on_list_select)
        self.img_canvas.bind("<Configure>", self._on_canvas_resize)
        self.meter_canvas.bind("<Configure>", lambda _e: self._draw_meter(
            self.current_result.prob if self.current_result and self.current_result.error is None else None,
            self.current_result.threshold if self.current_result else (self.engine.threshold or 0.37),
        ))
        self.bind("<Left>", lambda _e: self._step(-1))
        self.bind("<Right>", lambda _e: self._step(1))
        self.bind("<Home>", lambda _e: self._select_pos(0))
        self.bind("<End>", lambda _e: self._select_pos(len(self.visible_indices) - 1))
        self.img_canvas.bind("<MouseWheel>", lambda e: self._step(-1 if e.delta > 0 else 1))

    # ── Background model loading ─────────────────────────────────────────────
    def _load_model_bg(self) -> None:
        try:
            self.engine.load()
            self.events.put(("model_ready",))
        except Exception as exc:
            self.events.put(("model_error", str(exc)))

    # ── User actions ─────────────────────────────────────────────────────────
    def _ensure_ready(self) -> bool:
        if not self.model_ready:
            messagebox.showinfo("Loading", "Model is still loading. Please wait a moment.")
            return False
        return True

    def _run_selected_preset(self) -> None:
        if not self._ensure_ready():
            return
        label = self.preset_var.get()
        path = self.preset_map.get(label)
        if not path or not path.exists():
            messagebox.showwarning("Not Found", f"Dataset folder not found:\n{path}")
            return
        paths = list_images_in_folder(path)
        if not paths:
            messagebox.showwarning("Empty", f"No supported images found in:\n{path}")
            return
        self._start_scan(paths, label)

    def _open_files(self) -> None:
        if not self._ensure_ready():
            return
        chosen = filedialog.askopenfilenames(
            title="Select Chest X-Ray Image(s)",
            filetypes=[
                ("X-Ray Images", "*.png *.jpg *.jpeg *.dcm *.dicom"),
                ("All Files", "*.*"),
            ],
        )
        if not chosen:
            return
        self._start_scan([Path(p) for p in chosen], f"{len(chosen)} file(s)")

    def _open_folder(self) -> None:
        if not self._ensure_ready():
            return
        init_dir = str(DATASET_DIR) if DATASET_DIR.exists() else str(ROOT_DIR)
        folder = filedialog.askdirectory(title="Select Folder of Chest X-Ray Images", initialdir=init_dir)
        if not folder:
            return
        paths = list_images_in_folder(Path(folder))
        if not paths:
            messagebox.showwarning("Empty", f"No supported images found in:\n{folder}")
            return
        self._start_scan(paths, Path(folder).name)

    def _stop_scan(self) -> None:
        self.stop_event.set()
        self.btn_stop.configure(state="disabled")
        if self.scanning:
            self.status_var.set(f"Stopping... ({self.scan_done}/{self.scan_total})")

    # ── Progressive batched scanning ─────────────────────────────────────────
    def _start_scan(self, paths: list[Path], source_name: str) -> None:
        self.stop_event.set()
        self.scan_id += 1
        my_id = self.scan_id
        self.stop_event = threading.Event()
        my_stop = self.stop_event

        self.all_results.clear()
        self.visible_indices.clear()
        self.listbox.delete(0, "end")
        self.n_pneu = 0
        self.n_norm = 0
        self.scan_done = 0
        self.scan_total = len(paths)
        self.scanning = True
        self._update_counters()
        self.lbl_index.configure(text=f"0 / {len(paths)}")
        self.status_pill.configure(fg=SKY)
        self.status_var.set(f"Scanning {source_name}: 0/{len(paths)}")
        self.btn_stop.configure(state="normal")

        def worker() -> None:
            t_start = time.perf_counter()
            if not paths or my_stop.is_set():
                self.events.put(("scan_done", my_id, 0.0, my_stop.is_set()))
                return

            # Run 1st image immediately so the user sees a result right away
            first = self.engine.predict_one(paths[0])
            self.events.put(("batch_results", my_id, [first]))

            bs = self.engine.batch_size
            idx = 1
            while idx < len(paths) and not my_stop.is_set():
                chunk = paths[idx : idx + bs]
                res = self.engine.predict_batch(chunk)
                self.events.put(("batch_results", my_id, res))
                idx += bs

            elapsed = time.perf_counter() - t_start
            self.events.put(("scan_done", my_id, elapsed, my_stop.is_set()))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_events(self) -> None:
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "model_ready":
                    self.model_ready = True
                    dev = self.engine.device.type.upper()
                    self.status_pill.configure(fg=MINT)
                    self.status_var.set(f"{dev} • Ready (th={self.engine.threshold:.2f})")
                elif kind == "model_error":
                    self.status_pill.configure(fg=CORAL)
                    self.status_var.set("Model Load Error")
                    messagebox.showerror("Model Error", ev[1])
                elif kind == "batch_results":
                    _, sid, batch = ev
                    if sid != self.scan_id:
                        continue
                    was_empty = len(self.all_results) == 0
                    flt = self.filter_var.get()
                    for r in batch:
                        r_idx = len(self.all_results)
                        self.all_results.append(r)
                        self.scan_done += 1
                        if r.prediction == "Pneumonia":
                            self.n_pneu += 1
                        elif r.prediction == "Normal":
                            self.n_norm += 1
                        if self._matches_filter(r, flt):
                            self._append_list_row(r_idx, r)
                    self._update_counters()
                    self.status_var.set(f"Scanning {self.scan_done}/{self.scan_total}...")
                    if was_empty and self.visible_indices:
                        self._select_pos(0)
                    else:
                        self._refresh_index_label()
                elif kind == "scan_done":
                    _, sid, elapsed, cancelled = ev
                    if sid != self.scan_id:
                        continue
                    self.scanning = False
                    self.btn_stop.configure(state="disabled")
                    dev = self.engine.device.type.upper()
                    if cancelled:
                        self.status_pill.configure(fg=AMBER)
                        self.status_var.set(f"Stopped ({self.scan_done}/{self.scan_total})")
                    else:
                        self.status_pill.configure(fg=MINT)
                        self.status_var.set(f"{dev} • Done {self.scan_done} in {elapsed:.1f}s")
        except queue.Empty:
            pass
        self.after(40, self._poll_events)

    # ── List / Filter / Navigation ───────────────────────────────────────────
    def _matches_filter(self, r: PredResult, flt: str) -> bool:
        return flt == "All" or r.prediction == flt

    def _append_list_row(self, r_idx: int, r: PredResult) -> None:
        self.visible_indices.append(r_idx)
        pos = len(self.visible_indices) - 1
        if r.error:
            text = f"[ERR      ] {r.path.name}"
            fg = AMBER
        elif r.prediction == "Pneumonia":
            text = f"[PNEU {r.prob*100:4.0f}%] {r.path.name}"
            fg = CORAL
        else:
            text = f"[NORM {r.prob*100:4.0f}%] {r.path.name}"
            fg = MINT
        self.listbox.insert("end", text)
        self.listbox.itemconfig(pos, foreground=fg)

    def _set_filter(self, flt: str) -> None:
        self.filter_var.set(flt)
        self._refresh_filter_styles()
        self.visible_indices.clear()
        self.listbox.delete(0, "end")
        for idx, r in enumerate(self.all_results):
            if self._matches_filter(r, flt):
                self._append_list_row(idx, r)
        if self.visible_indices:
            self._select_pos(0)
        else:
            self._refresh_index_label()

    def _update_counters(self) -> None:
        self.lbl_total.configure(text=str(len(self.all_results)))
        self.lbl_pneu.configure(text=str(self.n_pneu))
        self.lbl_norm.configure(text=str(self.n_norm))

    def _refresh_index_label(self) -> None:
        sel = self.listbox.curselection()
        total = len(self.visible_indices)
        cur = (sel[0] + 1) if sel else 0
        self.lbl_index.configure(text=f"{cur} / {total}")

    def _on_list_select(self, _event: Any) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        pos = sel[0]
        if 0 <= pos < len(self.visible_indices):
            self._display_result(self.all_results[self.visible_indices[pos]])
            self._refresh_index_label()

    def _select_pos(self, pos: int) -> None:
        if not self.visible_indices:
            return
        pos = max(0, min(pos, len(self.visible_indices) - 1))
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(pos)
        self.listbox.see(pos)
        self._display_result(self.all_results[self.visible_indices[pos]])
        self._refresh_index_label()

    def _step(self, delta: int) -> None:
        if not self.visible_indices:
            return
        sel = self.listbox.curselection()
        cur = sel[0] if sel else 0
        self._select_pos(cur + delta)

    # ── Image & Verdict rendering ────────────────────────────────────────────
    def _display_result(self, res: PredResult) -> None:
        self.current_result = res

        # Load display image (reuse cached PIL if same file)
        if self.current_display_path != res.path:
            try:
                arr = decode_any_radiograph(res.path)
                u8 = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                self.current_pil = Image.fromarray(u8, mode="L").convert("RGB")
                self.current_display_path = res.path
            except Exception:
                self.current_pil = None
                self.current_display_path = None
        self._render_image()

        # Verdict styling right underneath the image
        if res.error:
            self.verdict_card.configure(bg=CARD, highlightbackground=AMBER)
            self.lbl_verdict.configure(text="ERROR", bg=CARD, fg=AMBER)
            self.lbl_prob_text.configure(text="", bg=CARD, fg=AMBER)
            self.meter_canvas.configure(bg=CARD)
            self.lbl_meta.configure(text=f"File: {res.path.name}  |  {res.error}", bg=CARD, fg=AMBER)
            self._draw_meter(None, res.threshold)
            return

        is_pneu = res.prediction == "Pneumonia"
        fg = CORAL if is_pneu else MINT
        bg = CORAL_BG if is_pneu else MINT_BG
        conf = confidence_label(res.prob, res.threshold)

        self.verdict_card.configure(bg=bg, highlightbackground=fg)
        self.lbl_verdict.configure(text=res.prediction.upper(), bg=bg, fg=fg)
        self.lbl_prob_text.configure(
            text=f"Pneumonia Probability: {res.prob * 100:.1f}%   •   Confidence: {conf}",
            bg=bg,
            fg=TEXT,
        )
        self.meter_canvas.configure(bg=bg)
        self._draw_meter(res.prob, res.threshold)

        dev = self.engine.device.type.upper()
        self.lbl_meta.configure(
            text=(
                f"File: {res.path.name}   |   Size: {res.width}×{res.height}   |   "
                f"Time: {res.elapsed_ms:.1f} ms   |   Threshold: {res.threshold:.2f}   |   Device: {dev}"
            ),
            bg=bg,
            fg="#CBD5E1",
        )

    def _draw_empty_canvas(self) -> None:
        self.img_canvas.delete("all")
        w = max(self.img_canvas.winfo_width(), 400)
        h = max(self.img_canvas.winfo_height(), 300)
        self.img_canvas.create_text(
            w // 2,
            h // 2 - 12,
            text="CXRNet Ready",
            fill=SKY,
            font=("Segoe UI", 16, "bold"),
        )
        self.img_canvas.create_text(
            w // 2,
            h // 2 + 16,
            text="Pick a dataset preset and click ▶ Run, or open image(s) / folder",
            fill=MUTED,
            font=("Segoe UI", 10),
        )

    def _on_canvas_resize(self, _event: Any) -> None:
        if self._resize_after:
            self.after_cancel(self._resize_after)
        self._resize_after = self.after(30, self._render_image)

    def _render_image(self) -> None:
        if self.current_pil is None:
            self._draw_empty_canvas()
            return
        cw = max(self.img_canvas.winfo_width() - 16, 100)
        ch = max(self.img_canvas.winfo_height() - 16, 100)
        iw, ih = self.current_pil.size
        scale = min(1.0, cw / iw, ch / ih)
        if scale >= 1.0:
            shown = self.current_pil
        else:
            nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
            shown = self.current_pil.resize((nw, nh), Image.Resampling.LANCZOS)
        self.current_photo = ImageTk.PhotoImage(shown)
        self.img_canvas.delete("all")
        self.img_canvas.create_image(
            self.img_canvas.winfo_width() // 2,
            self.img_canvas.winfo_height() // 2,
            image=self.current_photo,
            anchor="center",
        )

    def _draw_meter(self, prob: float | None, threshold: float) -> None:
        c = self.meter_canvas
        c.delete("all")
        w = max(c.winfo_width(), 300)
        y0, y1 = 4, 14
        # Track background
        c.create_rectangle(0, y0, w, y1, fill="#1E293B", outline="")
        if prob is not None:
            fill_w = max(2, int(w * max(0.0, min(1.0, prob))))
            color = CORAL if prob >= threshold else MINT
            c.create_rectangle(0, y0, fill_w, y1, fill=color, outline="")
        # Threshold vertical marker
        tx = int(w * max(0.0, min(1.0, threshold)))
        c.create_line(tx, 0, tx, 18, fill="#F8FAFC", width=2)


def run_self_test() -> int:
    import json
    import importlib.util

    print("=== CXRNet Viewer Self-Test (Zero-CSV) ===")
    engine = CXREngine()
    engine.load()
    print(
        f"Loaded CXRNet on {engine.device.type} | params={engine.param_count:,} | "
        f"T={engine.temperature:.4f} | th={engine.threshold:.4f} | batch={engine.batch_size}"
    )

    # Load Model/predict.py for parity check
    spec = importlib.util.spec_from_file_location("predict_cli", MODEL_DIR / "predict.py")
    assert spec and spec.loader
    predict_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predict_cli)

    samples = [
        next((DATASET_DIR / "Test" / "RSNA").rglob("*Normal*.png")),
        next((DATASET_DIR / "Test" / "RSNA").rglob("*Pneumonia*.png")),
        next((DATASET_DIR / "External_Stanford").rglob("*.jpg")),
    ]

    single_results = [engine.predict_one(p) for p in samples]
    batch_results = engine.predict_batch(samples)

    ok_all = True
    for p, sr, br in zip(samples, single_results, batch_results):
        cli_out = predict_cli.predict_single_image(p, checkpoint_path=CKPT_PATH)
        cli_prob = float(cli_out["probability_pneumonia"])
        diff_single = abs(sr.prob - cli_prob)
        diff_batch = abs(br.prob - sr.prob)
        ok = diff_single <= 1e-4 and diff_batch <= 1e-4 and sr.prediction == cli_out["prediction"]
        if not ok:
            ok_all = False
        print(
            json.dumps(
                {
                    "image": p.name,
                    "pred": sr.prediction,
                    "prob": round(sr.prob, 4),
                    "cli_prob": cli_prob,
                    "diff_single_cli": round(diff_single, 6),
                    "diff_batch_single": round(diff_batch, 6),
                    "ok": ok,
                }
            )
        )

    # Quick benchmark on External_Stanford (400 images)
    stanford_imgs = list_images_in_folder(DATASET_DIR / "External_Stanford")
    t0 = time.perf_counter()
    for i in range(0, len(stanford_imgs), engine.batch_size):
        engine.predict_batch(stanford_imgs[i : i + engine.batch_size])
    bench_s = time.perf_counter() - t0
    print(f"Benchmark External_Stanford: {len(stanford_imgs)} images in {bench_s:.2f}s ({len(stanford_imgs)/bench_s:.1f} img/s)")

    # Headless Tkinter GUI smoke test
    app = CXRViewerApp()
    app.withdraw()
    app.engine = engine
    app.model_ready = True
    app.all_results = single_results
    app._set_filter("All")
    app.update_idletasks()
    app.update()
    app.destroy()
    print("GUI SMOKE TEST: PASS")

    if not ok_all:
        print("SELF-TEST: FAIL")
        return 1
    print("SELF-TEST: PASS")
    return 0


def main() -> None:
    if "--self-test" in sys.argv:
        raise SystemExit(run_self_test())
    app = CXRViewerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
