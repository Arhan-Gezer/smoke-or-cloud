"""Live demo (issue #30, DESIGN.md K19): a window that runs the whole pipeline on a photo.

    python src/demo.py                      # opens outputs/demo/ if it has images
    python src/demo.py --folder D:/sahneler # any folder of .jpg / .png images
    python src/demo.py --check              # only check that the model files are in place

Pick a photo (button or the arrow keys for the folder's images). The window shows every YOLO
candidate with its decision: green = accepted as smoke, red = rejected by the verifier, and
the verdict for the whole photo. Space switches to "YOLO alone" (tuned threshold, blue boxes)
for the comparison. Works offline; models are read from outputs/models/ (config.MODELS_DIR).
"""
import argparse
import base64
import json
import queue
import threading
from pathlib import Path

import cv2
import numpy as np

from config import METRICS_DIR, MODELS_DIR, OUTPUT_DIR
from visualize import BLUE, GREEN, RED, YELLOW, draw_boxes, load_bundle, load_yolo, predict_image

DEMO_DIR = OUTPUT_DIR / "demo"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
VIEW_W, VIEW_H = 1180, 664  # largest size the photo is shown at


# --- logic without any window (tested in tests/test_demo.py) ---------------------------------

def required_files(models_dir=None):
    """(path, needed) for every file the demo reads; needed=False means optional."""
    models_dir = Path(models_dir or MODELS_DIR)
    files = [(models_dir / "yolo_best.pt", True), (models_dir / "main_verifier.json", False)]
    main = models_dir / "main_verifier.json"
    tag = json.loads(main.read_text())["tag"] if main.exists() else "with_conf"
    files += [(models_dir / f"lgbm_{tag}.pkl", True), (models_dir / f"lgbm_{tag}_meta.json", True),
              (METRICS_DIR / "evaluation_report.json", False)]
    return files


def yolo_tuned_threshold(report_path=None):
    """The tuned YOLO threshold for the "YOLO alone" view, or None if evaluate.py has not run."""
    path = Path(report_path or METRICS_DIR / "evaluation_report.json")
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("yolo_threshold_tuned_on_lgbm_train")


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def read_image(path):
    """cv2.imread does not open paths with non-ASCII characters on Windows; decode from bytes."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def verdict(cands, yolo_only=False, yolo_threshold=None):
    """(headline, colour) for the whole photo."""
    if yolo_only:
        n = int((cands["yolo_conf"] >= yolo_threshold).sum()) if len(cands) else 0
        return (f"YOLO alone: {n} smoke alarm{'s' if n != 1 else ''}", BLUE) if n else ("YOLO alone: no alarm", GREEN)
    if len(cands) == 0:
        return "No smoke: YOLO found no candidate", GREEN
    kept = int(cands["accepted"].sum())
    if kept:
        return f"SMOKE: {kept} box{'es' if kept != 1 else ''} accepted", RED
    return f"No smoke: {len(cands)} candidate{'s' if len(cands) != 1 else ''} rejected as cloud / haze", GREEN


def render(img_bgr, cands, yolo_only=False, yolo_threshold=None):
    """The photo with the boxes of the chosen view."""
    if len(cands) == 0:
        return img_bgr.copy()
    boxes = cands[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    if yolo_only:
        keep = cands["yolo_conf"].to_numpy() >= yolo_threshold
        return draw_boxes(img_bgr, boxes[keep], BLUE, [f"YOLO {c:.2f}" for c in cands["yolo_conf"][keep]])
    acc = cands["accepted"].to_numpy(dtype=bool)
    prob = cands["prob"].to_numpy(dtype=float)
    text = [("smoke" if a else "rejected") + ("" if np.isnan(p) else f" {p:.2f}") for a, p in zip(acc, prob)]
    out = draw_boxes(img_bgr, boxes[~acc], RED, [t for t, a in zip(text, acc) if not a])
    return draw_boxes(out, boxes[acc], GREEN, [t for t, a in zip(text, acc) if a])


def fit(img_bgr, max_w=VIEW_W, max_h=VIEW_H):
    scale = min(max_w / img_bgr.shape[1], max_h / img_bgr.shape[0], 1.0)
    if scale == 1.0:
        return img_bgr
    size = (int(img_bgr.shape[1] * scale), int(img_bgr.shape[0] * scale))
    return cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)


def png_base64(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("could not encode the image")
    return base64.b64encode(buf.tobytes())


class Pipeline:
    """Loads the models once and caches each photo's result."""

    def __init__(self, yolo_model, bundle):
        self.yolo, self.bundle, self.cache = yolo_model, bundle, {}

    def analyse(self, path):
        path = Path(path)
        if path not in self.cache:
            img = read_image(path)
            if img is None:
                raise ValueError(f"cannot read {path.name}")
            self.cache[path] = (img, predict_image(img, self.yolo, self.bundle))
        return self.cache[path]


# --- window ------------------------------------------------------------------------------------

def run_app(folder=None):
    import tkinter as tk
    from tkinter import filedialog, ttk

    root = tk.Tk()
    root.title("Smoke or Cloud? - live demo")
    # smaller laptop screens: leave room for the buttons, headline and table
    view_w = min(VIEW_W, root.winfo_screenwidth() - 40)
    view_h = min(VIEW_H, root.winfo_screenheight() - 360)
    root.configure(bg="white")
    jobs = queue.Queue()
    state = {"pipeline": None, "images": list_images(folder or DEMO_DIR), "index": -1, "photo": None,
             "yolo_thr": yolo_tuned_threshold(), "result": None}

    top = tk.Frame(root, bg="white", padx=10, pady=8)
    top.pack(fill="x")
    ttk.Button(top, text="Open photo...", command=lambda: open_photo()).pack(side="left")
    ttk.Button(top, text="< Prev", command=lambda: step(-1)).pack(side="left", padx=(8, 0))
    ttk.Button(top, text="Next >", command=lambda: step(1)).pack(side="left", padx=(4, 0))
    mode = tk.StringVar(value="verifier")
    ttk.Radiobutton(top, text="YOLO + verifier", variable=mode, value="verifier", command=lambda: show()).pack(side="left", padx=(20, 0))
    yolo_btn = ttk.Radiobutton(top, text="YOLO alone", variable=mode, value="yolo", command=lambda: show())
    yolo_btn.pack(side="left", padx=(8, 0))
    if state["yolo_thr"] is None:
        yolo_btn.state(["disabled"])
    status = tk.Label(top, text="Loading models...", bg="white", fg="#52606d", font=("Segoe UI", 10))
    status.pack(side="right")

    headline = tk.Label(root, text="", bg="white", font=("Segoe UI", 20, "bold"), pady=4)
    headline.pack(fill="x")
    picture = tk.Label(root, bg="#f0f2f5", width=view_w, height=view_h)
    picture.pack(padx=10)

    table = ttk.Treeview(root, columns=("conf", "prob", "decision"), height=5)
    for col, text, width in (("#0", "#", 50), ("conf", "YOLO confidence", 150), ("prob", "verifier P(smoke)", 150),
                             ("decision", "decision", 200)):
        table.heading(col, text=text)
        table.column(col, width=width, anchor="center")
    table.pack(pady=8)
    legend = tk.Label(root, bg="white", fg="#52606d", font=("Segoe UI", 10),
                      text="green: accepted as smoke    red: rejected by the verifier    blue: YOLO alone alarm")
    legend.pack(pady=(0, 8))

    def colour(bgr):
        return "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])

    def show():
        if state["result"] is None:
            return
        path, img, cands = state["result"]
        yolo_only = mode.get() == "yolo" and state["yolo_thr"] is not None
        text, col = verdict(cands, yolo_only, state["yolo_thr"])
        headline.configure(text=text, fg=colour(col))
        state["photo"] = tk.PhotoImage(data=png_base64(fit(render(img, cands, yolo_only, state["yolo_thr"]), view_w, view_h)))
        picture.configure(image=state["photo"], width=0, height=0)
        table.delete(*table.get_children())
        for i, r in enumerate(cands.itertuples(), start=1):
            prob = "-" if np.isnan(r.prob) else f"{r.prob:.2f}"
            dec = "smoke" if r.accepted else "rejected (cloud / haze)"
            if yolo_only:
                dec = "YOLO alarm" if r.yolo_conf >= state["yolo_thr"] else "below YOLO threshold"
            table.insert("", "end", text=str(i), values=(f"{r.yolo_conf:.2f}", prob, dec))
        pos = f"{state['index'] + 1}/{len(state['images'])}  " if state["index"] >= 0 else ""
        status.configure(text=f"{pos}{path.name}   verifier: {state['pipeline'].bundle['tag']}"
                              f"{' + cascade' if state['pipeline'].bundle.get('cascade') else ''}")

    def analyse(path):
        if state["pipeline"] is None:
            status.configure(text="Models are still loading...")
            return
        status.configure(text=f"Analysing {Path(path).name}...")
        threading.Thread(target=lambda: jobs.put(("result", path, *safe(state["pipeline"].analyse, path))),
                         daemon=True).start()

    def safe(fn, *args):
        try:
            return fn(*args), None
        except Exception as err:  # shown in the window, the demo must not crash
            return None, err

    def open_photo():
        name = filedialog.askopenfilename(title="Choose a photo", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if name:
            path = Path(name)
            state["images"] = list_images(path.parent)
            state["index"] = state["images"].index(path) if path in state["images"] else -1
            analyse(path)

    def step(delta):
        if state["images"]:
            state["index"] = (state["index"] + delta) % len(state["images"])
            analyse(state["images"][state["index"]])

    def poll():
        while not jobs.empty():
            kind, *rest = jobs.get()
            if kind == "loaded":
                pipeline, err = rest
                if err:
                    status.configure(text=f"Model files missing or broken: {err}", fg="#c0392b")
                else:
                    state["pipeline"] = pipeline
                    status.configure(text="Ready. Open a photo or press the right arrow.")
                    if state["images"]:
                        step(1)
            else:
                path, result, err = rest
                if err:
                    status.configure(text=f"{Path(path).name}: {err}", fg="#c0392b")
                else:
                    state["result"] = (Path(path), *result)
                    status.configure(fg="#52606d")
                    show()
        root.after(100, poll)

    threading.Thread(target=lambda: jobs.put(("loaded", *safe(lambda: Pipeline(load_yolo(), load_bundle())))),
                     daemon=True).start()
    root.bind("<Right>", lambda e: step(1))
    root.bind("<Left>", lambda e: step(-1))
    root.bind("<space>", lambda e: (mode.set("yolo" if mode.get() == "verifier" and state["yolo_thr"] else "verifier"), show()))
    root.bind("o", lambda e: open_photo())
    root.after(100, poll)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", help=f"folder of demo photos (default: {DEMO_DIR})")
    parser.add_argument("--check", action="store_true", help="check the model files and exit")
    args = parser.parse_args()
    if args.check:
        missing = 0
        for path, needed in required_files():
            ok = path.exists()
            missing += needed and not ok
            print(f"{'ok     ' if ok else ('MISSING' if needed else 'absent ')} {path}{'' if needed else '  (optional)'}")
        print(f"photos in {args.folder or DEMO_DIR}: {len(list_images(args.folder or DEMO_DIR))}")
        raise SystemExit(1 if missing else 0)
    run_app(args.folder)
