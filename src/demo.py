"""Live demo (issue #30, DESIGN.md K19): a window that runs the whole pipeline on a photo.

    python src/demo.py                      # opens outputs/demo/ if it has images
    python src/demo.py --folder D:/sahneler # any folder of .jpg / .png images
    python src/demo.py --check              # only check that the model files are in place
    python src/demo.py --decision equal_recall   # the verifier alone decides (it can overrule YOLO)

Pick a photo (button or the arrow keys for the folder's images). The window shows every YOLO
candidate with its decision: green = accepted as smoke, red = rejected by the verifier, and
the verdict for the whole photo. Space switches to "YOLO alone" (tuned threshold, blue boxes)
for the comparison. Click a box, or its row in the table, to see why: the image processing
steps of that box and the features that pushed the decision. Escape closes that window.
Works offline; models are read from outputs/models/ (config.MODELS_DIR).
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
from visualize import (BLUE, DECISIONS, GREEN, PLAIN_NAMES, RED, dip_panel, draw_boxes, explain_candidate, load_bundle,
                       load_yolo, predict_image)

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


def box_at(cands, x, y):
    """Row number of the candidate under a point (the smallest one if boxes overlap), else None."""
    if len(cands) == 0:
        return None
    b = cands[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    inside = (b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3])
    area = np.where(inside, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), np.inf)
    return int(np.argmin(area)) if inside.any() else None


def reasons_text(row, reasons, bundle):
    """(headline, [(text, contribution), ...]) for the "why" window."""
    prob = "" if np.isnan(row.prob) else f", verifier P(smoke) {row.prob:.2f}"
    cascade = bundle.get("cascade")
    passed_by_yolo = cascade is not None and row.yolo_conf >= cascade["t_conf"]
    decision = "accepted as smoke" if row.accepted else "rejected as cloud / haze"
    how = " because YOLO is already sure" if row.accepted and passed_by_yolo else ""
    head = f"This box is {decision}{how}  (YOLO confidence {row.yolo_conf:.2f}{prob})"
    lines = []
    for name, value, contribution in reasons:
        shown = ("no horizon" if np.isnan(value) else "yes" if value >= 0.5 else "no") if name == "touches_ground" else (
            "not available" if np.isnan(value) else f"{value:.2f}")
        side = "towards smoke" if contribution > 0 else "towards cloud"
        lines.append((f"{PLAIN_NAMES.get(name, name)}: {shown}  ->  {side} ({contribution:+.2f})", contribution))
    return head, lines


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

def run_app(folder=None, decision="cascade"):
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
             "yolo_thr": yolo_tuned_threshold(), "result": None, "scale": 1.0, "why": None}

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
                      text="green: accepted as smoke    red: rejected by the verifier    blue: YOLO alone alarm"
                           "    |    click a box or a row: why?")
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
        view = fit(render(img, cands, yolo_only, state["yolo_thr"]), view_w, view_h)
        state["scale"] = view.shape[1] / img.shape[1]
        state["photo"] = tk.PhotoImage(data=png_base64(view))
        picture.configure(image=state["photo"], width=0, height=0)
        table.delete(*table.get_children())
        for i, r in enumerate(cands.itertuples(), start=1):
            prob = "-" if np.isnan(r.prob) else f"{r.prob:.2f}"
            dec = "smoke" if r.accepted else "rejected (cloud / haze)"
            if yolo_only:
                dec = "YOLO alarm" if r.yolo_conf >= state["yolo_thr"] else "below YOLO threshold"
            table.insert("", "end", iid=str(i - 1), text=str(i), values=(f"{r.yolo_conf:.2f}", prob, dec))
        pos = f"{state['index'] + 1}/{len(state['images'])}  " if state["index"] >= 0 else ""
        status.configure(text=f"{pos}{path.name}   verifier: {state['pipeline'].bundle['tag']}"
                              f"{' + cascade' if state['pipeline'].bundle.get('cascade') else ''}")

    def close_why():
        if state["why"] is not None:
            state["why"][0].destroy()
            state["why"] = None

    def open_why(index):
        """Second window: DIP steps of one candidate and the features behind the decision."""
        path, img, cands = state["result"]
        row = cands.iloc[index]
        box = tuple(row[["x1", "y1", "x2", "y2"]].astype(float))
        bundle = state["pipeline"].bundle
        head, lines = reasons_text(row, explain_candidate(img, box, row["yolo_conf"], bundle), bundle)
        close_why()
        win = tk.Toplevel(root, bg="white")
        win.title(f"Why?  {path.name}, box {index + 1}")
        tk.Label(win, text=head, bg="white", font=("Segoe UI", 15, "bold"),
                 fg=colour(GREEN if row["accepted"] else RED), pady=8).pack(fill="x")
        photo = tk.PhotoImage(data=png_base64(fit(dip_panel(img, box, columns=5), root.winfo_screenwidth() - 80,
                                                  root.winfo_screenheight() - 380)))
        tk.Label(win, image=photo, bg="white").pack(padx=10)
        tk.Label(win, text="Features that pushed the verifier most (log-odds):" if lines else
                 "No feature explanation for this box", bg="white", fg="#52606d", font=("Segoe UI", 11), pady=4).pack()
        for text, contribution in lines:
            tk.Label(win, text=text, bg="white", font=("Segoe UI", 12),
                     fg="#1e7a34" if contribution > 0 else "#b3261e").pack(anchor="center")
        tk.Label(win, text="", bg="white").pack()
        win.bind("<Escape>", lambda e: close_why())
        win.protocol("WM_DELETE_WINDOW", close_why)
        win.focus_force()
        state["why"] = (win, photo)  # keep the picture alive

    def on_row(_event):
        chosen = table.selection()
        if chosen and state["result"] is not None:
            open_why(int(chosen[0]))

    def on_click(event):
        if state["result"] is None:
            return
        index = box_at(state["result"][2], event.x / state["scale"], event.y / state["scale"])
        if index is not None:
            table.selection_set(str(index))  # fires on_row

    table.bind("<<TreeviewSelect>>", on_row)
    picture.bind("<Button-1>", on_click)

    def analyse(path):
        close_why()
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

    threading.Thread(target=lambda: jobs.put(("loaded", *safe(lambda: Pipeline(load_yolo(), load_bundle(decision=decision))))),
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
    parser.add_argument("--decision", choices=DECISIONS, default="cascade",
                        help="equal_recall: the verifier alone, may also reject a box YOLO is sure about")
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
    run_app(args.folder, args.decision)
