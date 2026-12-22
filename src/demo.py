"""Live demo (issue #30, DESIGN.md K19): a window that runs the whole pipeline on a photo.

    python src/demo.py                      # opens outputs/demo/ if it has images
    python src/demo.py --folder D:/sahneler # any folder of .jpg / .png images
    python src/demo.py --check              # only check that the model files are in place
    python src/demo.py --decision equal_recall   # the verifier alone decides (it can overrule YOLO)
    python src/demo.py --sequence outputs/demo/sequences/<name>   # one FIgLib sequence, camera memory

Pick a photo (button or the arrow keys for the folder's images). The window shows every YOLO
candidate with its decision: green = accepted as smoke, red = rejected by the verifier, and
the verdict for the whole photo. Space switches to "YOLO alone" (tuned threshold, blue boxes)
for the comparison. Click a box, or its row in the table, to see why: the image processing
steps of that box and the features that pushed the decision. Escape closes that window.
Works offline; models are read from outputs/models/ (config.MODELS_DIR).

Sequence mode (DESIGN.md 5.6) plays the frames of one fire twice, side by side: YOLO alone and
our system (camera memory, weak boxes, pixel change). Boxes and decisions come from memory.py,
the thresholds from outputs/metrics/memory.json. YOLO runs on the CPU, once per frame at the start.
Keys: space play/pause, arrows one frame, T the threshold of YOLO alone, D the pixel change of a
box (click a box to choose it), Escape close.
"""
import argparse
import base64
import json
import queue
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import memory
import motion
from config import METRICS_DIR, MODELS_DIR, OUTPUT_DIR, YOLO_CONF_THRESHOLD
from evaluate import seconds_from_ignition
from visualize import (BLUE, DECISIONS, GREEN, PLAIN_NAMES, RED, dip_panel, draw_boxes, explain_candidate, load_bundle,
                       load_yolo, predict_image)

DEMO_DIR = OUTPUT_DIR / "demo"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
VIEW_W, VIEW_H = 1180, 664  # largest size the photo is shown at
PLAY_MS = 1000              # sequence mode: time per frame while playing
CHANGE_SCALE = 40           # grey levels shown as the brightest colour of the difference map
BOX_COLUMNS = ["rel_path", "x1", "y1", "x2", "y2", "yolo_conf", "pixel_change"]
# view -> (method of memory.py, setting in memory.json)
SEQUENCE_VIEWS = {"ours": ("memory_full", "budget"), "tuned": ("yolo_tuned", "as_yolo"),
                  "same_budget": ("yolo_tuned", "budget")}
YOLO_VIEW_NAMES = {"tuned": "tuned", "same_budget": "same false-alarm budget"}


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


# --- sequence mode, logic without any window ---------------------------------------------------

def sequence_frames(folder):
    """The frames of one FIgLib sequence in time order, with the columns memory.py works on."""
    timed = [(seconds_from_ignition(p.name), p) for p in list_images(folder)]
    timed = sorted((s, p) for s, p in timed if s is not None)
    if not timed:
        raise ValueError(f"no FIgLib frames in {folder} (file names like 1465063380_m02220.jpg are expected)")
    name = Path(folder).resolve().name
    return pd.DataFrame({"rel_path": [p.name for _, p in timed], "path": [p for _, p in timed], "group": name,
                         "sequence": name, "minute": [s / 60 for s, _ in timed], "position": range(len(timed)),
                         "has_smoke": [s >= 0 for s, _ in timed]})


def sequence_thresholds(path=None):
    """{view: threshold} from the memory.json that memory.py writes."""
    path = Path(path or METRICS_DIR / "memory.json")
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python src/memory.py, or copy the file from Drive")
    try:
        chosen = json.loads(path.read_text())["thresholds"]
        return {view: float(chosen[setting][method]) for view, (method, setting) in SEQUENCE_VIEWS.items()}
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(f"{path} does not have the thresholds of the sequence mode ({err!r}): "
                         "run python src/memory.py --collect and then python src/memory.py") from err


def load_cpu_yolo():
    """The GPU may be busy with a training run, and the presentation laptop may not have one."""
    model = load_yolo()
    model.overrides["device"] = "cpu"
    return model


def read_frame(path):
    img = read_image(path)
    if img is None:
        raise ValueError(f"cannot read {Path(path).name}")
    return img


def analyse_sequence(frames, model, progress=lambda done, total: None):
    """The candidate tables of memory.build_tables; progress is called after every frame."""
    images = ((f.rel_path, read_frame(f.path)) for f in frames.itertuples())
    rows = []
    for done, found in enumerate(memory.boxes_with_change(images, model), start=1):
        rows += found
        progress(done, len(frames))
    boxes = pd.DataFrame(rows, columns=BOX_COLUMNS).astype({c: float for c in BOX_COLUMNS[1:]})
    return memory.build_tables(frames, boxes[boxes["yolo_conf"] >= YOLO_CONF_THRESHOLD], boxes)


def sequence_decisions(tables, thresholds):
    """{view: candidate table with the column `alarm`}."""
    out = {}
    for view, (method, _) in SEQUENCE_VIEWS.items():
        table = memory.table_for(tables, method)
        out[view] = table.assign(alarm=memory.decide(table, method, thresholds[view]))
    return out


def counts_until(frames, table, position):
    """(false alarms, minute of the first alarm after ignition or None) up to a frame. A frame
    counts once, however many boxes it has; the frames that fill the memory do not count."""
    row = memory.per_sequence(frames[frames["position"] <= position], table, table["alarm"].to_numpy(dtype=bool)).iloc[0]
    return int(row["false_frames"]), None if pd.isna(row["first_alarm"]) else float(row["first_alarm"])


def whole_minutes(minute):
    return int(abs(minute) + 0.5)


def minute_text(minute):
    if minute == 0:
        return "at ignition"
    return f"{whole_minutes(minute)} min {'before' if minute < 0 else 'after'} ignition"


def counts_text(false_alarms, first_alarm):
    first = "none yet" if first_alarm is None else f"{whole_minutes(first_alarm)} min after ignition"
    return f"False alarms: {false_alarms}     First alarm: {first}"


def timeline_states(frames, table):
    """One word per frame: filling, quiet, false (alarm before ignition) or found (after it)."""
    alarms = set(table.loc[table["alarm"], "rel_path"])
    return ["filling" if f.position < memory.MEMORY_FRAMES else "quiet" if f.rel_path not in alarms
            else "found" if f.has_smoke else "false" for f in frames.itertuples()]


def ignition_index(frames):
    """Number of frames before ignition; None if the folder has only one side of it."""
    before = int((~frames["has_smoke"].astype(bool)).sum())
    return before if 0 < before < len(frames) else None


def no_alarm_reason(row, threshold):
    """Why a candidate of our system is not an alarm. Only the wording is decided here."""
    if row.position < memory.MEMORY_FRAMES:
        return "memory is filling"
    if row.yolo_conf < YOLO_CONF_THRESHOLD:
        return "too weak"
    if row.novelty < threshold:        # nothing stood there: the box itself is weak, not old
        return "seen before" if row.memory > 0 else "too weak"
    return "no pixel change"


def shown_boxes(table, rel_path, ours):
    """The boxes drawn on one side: alarms, and on our side also the other candidates."""
    t = table[table["rel_path"] == rel_path]
    return t[t["alarm"] | (ours & (t["yolo_conf"] >= YOLO_CONF_THRESHOLD))]


def pick_box(boxes, selected=None):
    """The selected box (a row label) if it is in this frame, else the most confident one, else None."""
    if len(boxes) == 0:
        return None
    return boxes.loc[selected if selected in boxes.index else boxes["yolo_conf"].idxmax()]


def change_panel(now, olds, box, size=320):
    """(now, previous frame, difference map, ratio) for one box: what motion.pixel_change measures.

    olds: the frames in the memory, oldest first. The map is against the mean of all of them, as in
    the rule. The box is outlined on every picture. None without an earlier frame.
    """
    olds = [o for o in olds if o.shape == now.shape]
    if not olds:
        return None
    gray = motion.registration_gray(now)
    shifts = [motion.shift_between(gray, motion.registration_gray(o), now.shape) for o in olds]
    inside, ring = motion.box_and_ring(box)
    crop, old_crops = motion.square_crop(now, box), [motion.square_crop(o, box, s) for o, s in zip(olds, shifts)]
    diff = motion.difference_map(crop, old_crops, ring)
    heat = cv2.applyColorMap(np.clip(diff * 255 / CHANGE_SCALE, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    ys, xs = np.nonzero(inside)
    scale, out = size / motion.CROP, []
    for picture in (crop, old_crops[-1], heat):
        big = cv2.resize(picture, (size, size), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(big, (int(xs.min() * scale), int(ys.min() * scale)),
                      (int((xs.max() + 1) * scale) - 1, int((ys.max() + 1) * scale) - 1), (255, 255, 255), 1)
        out.append(big)
    return (*out, motion.pixel_change(now, olds, box, shifts))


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


def run_sequence(folder):
    """Window of the sequence mode. Raises before it opens if a file is missing."""
    import tkinter as tk

    frames, thresholds = sequence_frames(folder), sequence_thresholds()
    if not (MODELS_DIR / "yolo_best.pt").exists():
        raise FileNotFoundError(f"{MODELS_DIR / 'yolo_best.pt'} is missing: copy it from Drive")

    ink, soft, alarm_red, found_blue = "#1f2933", "#52606d", "#d92d20", "#257de0"
    cell_colours = {"filling": "#d5dae0", "quiet": "#eef1f4", "false": alarm_red, "found": found_blue}
    root = tk.Tk()
    root.title(f"Smoke or Cloud? - {frames['sequence'].iloc[0]}")
    root.configure(bg="white")
    # negative font sizes are pixels, so the layout has the same height at every display scaling
    view_w = (min(root.winfo_screenwidth(), 1900) - 40) // 2
    view_h = root.winfo_screenheight() - 350
    first = read_frame(frames["path"].iloc[0])
    fitted = fit(first, view_w, view_h)
    view_w, view_h = fitted.shape[1], fitted.shape[0]
    jobs = queue.Queue()
    state = {"index": 0, "decisions": None, "yolo_view": "tuned", "playing": None, "selected": None,
             "photo": None, "scale": 1.0, "change": None}

    headline = tk.Label(root, text=f"Analysing {len(frames)} frames...", bg="white", fg=ink, font=("Segoe UI", -28, "bold"))
    headline.pack(fill="x", pady=(4, 0))
    note = tk.Label(root, text="Loading YOLO...", bg="white", fg=soft, font=("Segoe UI", -14))
    note.pack(fill="x")
    sides = tk.Frame(root, bg="white")
    sides.pack(padx=10)
    panels = {}
    for column, (side, title) in enumerate((("yolo", "YOLO alone"), ("ours", "Our system"))):
        frame = tk.Frame(sides, bg="white")
        frame.grid(row=0, column=column, padx=5)
        name = tk.Label(frame, text=title, bg="white", fg=ink, font=("Segoe UI", -18, "bold"))
        name.pack()
        counts = tk.Label(frame, text="", bg="white", fg=ink, font=("Segoe UI", -16))
        counts.pack()
        canvas = tk.Canvas(frame, width=view_w, height=view_h, bg="#f0f2f5", highlightthickness=0)
        canvas.pack()
        panels[side] = {"name": name, "counts": counts, "canvas": canvas}
    label_w, bar_w, row_h, bar_top = 90, 2 * view_w + 10, 20, 18
    cell_w = (bar_w - label_w) / len(frames)
    bar = tk.Canvas(root, width=bar_w, height=bar_top + 2 * row_h + 6, bg="white", highlightthickness=0)
    bar.pack(pady=(6, 0))
    legend = tk.Frame(root, bg="white")
    legend.pack()
    for kind, text in (("filling", "memory is filling"), ("quiet", "no alarm"), ("false", "false alarm"),
                       ("found", "alarm after ignition")):
        tk.Label(legend, bg=cell_colours[kind], width=2, font=("Segoe UI", -10), relief="solid", bd=1).pack(side="left")
        tk.Label(legend, text=text, bg="white", fg=soft, font=("Segoe UI", -13)).pack(side="left", padx=(4, 16))
    tk.Label(root, bg="white", fg=soft, font=("Segoe UI", -13),
             text="Space: play / pause    Left / Right: one frame    T: YOLO threshold    "
                  "D: pixel change of a box (click one to choose it)    Esc: close").pack(pady=(0, 4))

    def tk_image(img, parent=root):
        return tk.PhotoImage(master=parent, data=png_base64(img))

    def draw_box(canvas, row, text, alarm):
        x1, y1, x2, y2 = (v * state["scale"] for v in (row.x1, row.y1, row.x2, row.y2))
        colour = alarm_red if alarm else "#c3cad2"
        canvas.create_rectangle(x1, y1, x2, y2, outline=colour, width=4 if alarm else 1)
        if row.Index == state["selected"]:
            canvas.create_rectangle(x1 - 5, y1 - 5, x2 + 5, y2 + 5, outline="white", dash=(4, 3))
        label = canvas.create_text(x1, y1 - 5, text=text, anchor="sw", fill="white" if alarm else ink,
                                   font=("Segoe UI", -14, "bold" if alarm else "normal"))
        left, top, right, bottom = canvas.bbox(label)
        dx = min(0, view_w - 4 - right) if left > 3 else 4 - left
        dy = y2 + 5 - top if top < 2 else 0          # no room above the box: below it
        canvas.move(label, dx, dy)
        canvas.create_rectangle(left + dx - 3, top + dy - 1, right + dx + 3, bottom + dy + 1, fill=colour, outline="")
        canvas.tag_raise(label)

    def side_table(side):
        return state["decisions"]["ours" if side == "ours" else state["yolo_view"]]

    def boxes_of(side):
        return shown_boxes(side_table(side), frames["rel_path"].iloc[state["index"]], side == "ours")

    def show():
        if state["decisions"] is None:
            return
        frame = frames.iloc[state["index"]]
        img = read_frame(frame["path"])
        view = fit(img, view_w, view_h)
        state["scale"], state["photo"] = view.shape[1] / img.shape[1], tk_image(view)
        filling = frame["position"] < memory.MEMORY_FRAMES
        headline.configure(text=minute_text(frame["minute"]))
        note.configure(text=f"Memory is filling ({frame['position'] + 1}/{memory.MEMORY_FRAMES}): these frames are not counted"
                       if filling else f"Frame {frame['position'] + 1} of {len(frames)}")
        view_name = YOLO_VIEW_NAMES[state["yolo_view"]]
        panels["yolo"]["name"].configure(text=f"YOLO alone  (threshold {thresholds[state['yolo_view']]:.2f}, {view_name})")
        for side, panel in panels.items():
            panel["counts"].configure(text=counts_text(*counts_until(frames, side_table(side), state["index"])))
            canvas = panel["canvas"]
            canvas.delete("all")
            canvas.create_image(0, 0, image=state["photo"], anchor="nw")
            for row in sorted(boxes_of(side).itertuples(), key=lambda r: (r.alarm, r.yolo_conf)):       # the surest alarm on top
                text = f"{row.yolo_conf:.2f}" if row.alarm else no_alarm_reason(row, thresholds["ours"])
                draw_box(canvas, row, text, row.alarm)
        show_timeline()
        if state["change"] is not None:
            show_change()

    def show_timeline():
        bar.delete("all")
        for line, (side, text) in enumerate((("yolo", "YOLO alone"), ("ours", "Our system"))):
            y = bar_top + line * row_h
            bar.create_text(0, y + row_h / 2, text=text, anchor="w", fill=ink, font=("Segoe UI", -13))
            for i, kind in enumerate(timeline_states(frames, side_table(side))):
                x = label_w + i * cell_w
                bar.create_rectangle(x + 1, y + 1, x + cell_w - 1, y + row_h - 1, fill=cell_colours[kind], outline="#b8c0c8")
        x = label_w + state["index"] * cell_w
        bar.create_rectangle(x, bar_top - 1, x + cell_w, bar_top + 2 * row_h + 1, outline=ink, width=3)
        at = ignition_index(frames)
        if at is not None:
            x = label_w + at * cell_w
            bar.create_line(x, bar_top - 4, x, bar_top + 2 * row_h + 6, fill="#f08c00", width=3)
            bar.create_text(x, 0, text="ignition", anchor="n", fill="#b35f00", font=("Segoe UI", -13, "bold"))

    def go(index):
        if state["decisions"] is not None and 0 <= index < len(frames):
            state["index"], state["selected"] = index, None
            show()

    def pause():
        if state["playing"] is not None:
            root.after_cancel(state["playing"])
            state["playing"] = None

    def tick():
        state["playing"] = None
        if state["index"] < len(frames) - 1:
            go(state["index"] + 1)
            state["playing"] = root.after(PLAY_MS, tick)

    def toggle_play(_event=None):
        if state["decisions"] is None:
            return
        if state["playing"] is not None:
            pause()
            return
        if state["index"] == len(frames) - 1:      # at the end: start again
            go(0)
        state["playing"] = root.after(PLAY_MS, tick)

    def step(delta):
        pause()
        go(state["index"] + delta)

    def on_bar(event):
        if event.x >= label_w:
            pause()
            go(int((event.x - label_w) / cell_w))

    def on_picture(side, event):
        if state["decisions"] is None:
            return
        pause()
        boxes = boxes_of(side)
        hit = box_at(boxes, event.x / state["scale"], event.y / state["scale"])
        # both sides come from the same YOLO run: find the clicked box in the table of our system
        state["selected"] = None
        if hit is not None:
            ours, box = boxes_of("ours"), boxes.iloc[hit]
            same = (ours[["x1", "y1", "x2", "y2"]] == box[["x1", "y1", "x2", "y2"]].astype(float)).all(axis=1)
            state["selected"] = ours.index[same][0] if same.any() else None
        show()

    def switch_threshold(_event=None):
        state["yolo_view"] = "same_budget" if state["yolo_view"] == "tuned" else "tuned"
        show()

    def close_change(_event=None):
        if state["change"] is not None:
            state["change"]["window"].destroy()
            state["change"] = None

    def toggle_change(_event=None):
        if state["change"] is not None:
            close_change()
        elif state["decisions"] is not None:
            window = tk.Toplevel(root, bg="white")
            window.title("Pixel change")
            state["change"] = {"window": window, "body": None, "photos": []}
            window.protocol("WM_DELETE_WINDOW", close_change)
            bind_keys(window, close_change)
            show_change()
            window.focus_force()

    def show_change():
        """Now, the previous frame and the difference map for the selected or most confident box."""
        change = state["change"]
        if change["body"] is not None:
            change["body"].destroy()
        body = change["body"] = tk.Frame(change["window"], bg="white", padx=10, pady=8)
        body.pack()
        index, change["photos"] = state["index"], []
        row = pick_box(boxes_of("ours"), state["selected"])
        panel = None
        if row is not None:
            olds = [read_frame(p) for p in frames["path"].iloc[max(0, index - memory.MEMORY_FRAMES):index]]
            panel = change_panel(read_frame(frames["path"].iloc[index]), olds, tuple(row[["x1", "y1", "x2", "y2"]].astype(float)))
        if panel is None:
            tk.Label(body, text="No candidate box in this frame" if row is None else "No earlier frame to compare with",
                     bg="white", fg=ink, font=("Segoe UI", -18), padx=60, pady=40).pack()
            return
        *pictures, ratio = panel
        decision = "ALARM" if row["alarm"] else f"no alarm: {no_alarm_reason(row, thresholds['ours'])}"
        tk.Label(body, text=f"{minute_text(frames['minute'].iloc[index])}, YOLO confidence {row['yolo_conf']:.2f}  -  {decision}",
                 bg="white", fg=alarm_red if row["alarm"] else ink, font=("Segoe UI", -18, "bold")).grid(row=0, column=0, columnspan=3)
        tk.Label(body, text=f"The box changed {ratio:.1f} times as much as its surroundings "
                            f"(an alarm starts from {memory.PIXEL_RATIO:.1f})",
                 bg="white", fg=soft, font=("Segoe UI", -15)).grid(row=1, column=0, columnspan=3, pady=(0, 6))
        used = min(index, memory.MEMORY_FRAMES)
        titles = ("This frame", "Previous frame", f"Difference from the last {used} frames" if used > 1 else "Difference")
        for column, (title, picture) in enumerate(zip(titles, pictures)):
            photo = tk_image(picture, change["window"])
            change["photos"].append(photo)             # keep the pictures alive
            tk.Label(body, text=title, bg="white", fg=ink, font=("Segoe UI", -15)).grid(row=2, column=column)
            tk.Label(body, image=photo, bg="white").grid(row=3, column=column, padx=4)

    def bind_keys(window, on_escape):
        window.bind("<space>", toggle_play)
        window.bind("<Right>", lambda e: step(1))
        window.bind("<Left>", lambda e: step(-1))
        for key, action in (("t", switch_threshold), ("d", toggle_change)):
            window.bind(key, action)
            window.bind(key.upper(), action)
        window.bind("<Escape>", on_escape)

    def work():
        try:
            model = load_cpu_yolo()
            tables = analyse_sequence(frames, model, lambda done, total: jobs.put(("progress", (done, total))))
            jobs.put(("done", sequence_decisions(tables, thresholds)))
        except Exception as err:  # shown in the window
            jobs.put(("error", err))

    def poll():
        while not jobs.empty():
            kind, value = jobs.get()
            if kind == "progress":
                done, total = value
                note.configure(text=f"YOLO and pixel change: frame {done} of {total}")
                bar.delete("all")
                bar.create_rectangle(label_w, bar_top, bar_w - 1, bar_top + row_h, outline="#b8c0c8")
                bar.create_rectangle(label_w, bar_top, label_w + (bar_w - label_w - 1) * done / total, bar_top + row_h,
                                     fill=found_blue, outline="")
            elif kind == "error":
                headline.configure(text="The sequence could not be analysed", fg=alarm_red)
                note.configure(text=str(value), fg=alarm_red)
                return
            else:
                state["decisions"] = value
                show()
                return
        root.after(50, poll)

    root.update_idletasks()              # top of the screen, so a small laptop shows the whole window
    root.geometry(f"+{max(0, (root.winfo_screenwidth() - root.winfo_reqwidth()) // 2 - 8)}+0")
    bind_keys(root, lambda e: root.destroy())
    bar.bind("<Button-1>", on_bar)
    for side, panel in panels.items():
        panel["canvas"].bind("<Button-1>", lambda e, side=side: on_picture(side, e))
    threading.Thread(target=work, daemon=True).start()
    root.after(50, poll)
    root.focus_force()
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", help=f"folder of demo photos (default: {DEMO_DIR})")
    parser.add_argument("--decision", choices=DECISIONS, default="cascade",
                        help="equal_recall: the verifier alone, may also reject a box YOLO is sure about")
    parser.add_argument("--check", action="store_true", help="check the model files and exit")
    parser.add_argument("--sequence", metavar="FOLDER", help="play one FIgLib sequence: YOLO alone against the camera memory")
    args = parser.parse_args()
    if args.check:
        missing = 0
        for path, needed in required_files():
            ok = path.exists()
            missing += needed and not ok
            print(f"{'ok     ' if ok else ('MISSING' if needed else 'absent ')} {path}{'' if needed else '  (optional)'}")
        print(f"photos in {args.folder or DEMO_DIR}: {len(list_images(args.folder or DEMO_DIR))}")
        raise SystemExit(1 if missing else 0)
    if args.sequence:
        try:
            run_sequence(args.sequence)
        except (OSError, ValueError) as err:
            raise SystemExit(f"Sequence mode cannot start: {err}")
        raise SystemExit(0)
    run_app(args.folder, args.decision)
