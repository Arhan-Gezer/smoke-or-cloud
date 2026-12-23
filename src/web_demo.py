"""Demo application in the browser, fully offline (DESIGN.md K30). No package beyond the project's own.

    python src/web_demo.py                         # opens the application (http://127.0.0.1:8360)
    python src/web_demo.py --build california FOLDER [FOLDER ...] --title "Southern California"

Three rooms:
  Watch room     the cameras of a package play at the same time; one switch goes from YOLO alone to
                 our system
  One fire       one camera frame by frame, with the reason for every decision
  Check a photo  any photo runs through the whole pipeline: YOLO, CNN, image processing

A package is a set of FIgLib fires computed in advance (--build), so nothing is calculated during the
talk and the first two rooms cannot stall. Only an uploaded photo is processed live. Boxes, memory and
decisions come from memory.py through demo.py; this file adds no rule of its own.
"""
import argparse
import base64
import json
import mimetypes
import re
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

import crop_cnn
import memory
from config import MODELS_DIR, OUTPUT_DIR, REPO_DIR
from demo import (IMAGE_SUFFIXES, Pipeline, analyse_sequence, change_panel, list_images, load_cpu_yolo,
                  no_alarm_reason, read_frame, sequence_decisions, sequence_frames, sequence_thresholds, shown_boxes)
from features.common import dark_channel
from visualize import DECISIONS, PLAIN_NAMES, context_window, explain_candidate, load_bundle

WEB_DIR = REPO_DIR / "web"
PACKAGES_DIR = OUTPUT_DIR / "demo" / "packages"
SAMPLES_DIR = OUTPUT_DIR / "demo" / "photos"
QUIZ_DIR = OUTPUT_DIR / "demo" / "quiz"          # quiz.json: [{"image", "smoke", "answer"}]
PORT = 8360
FRAME_W, THUMB_W, PANEL = 1280, 640, 320
MAX_UPLOAD = 25 * 1024 * 1024
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".json": "application/json",
         ".woff2": "font/woff2", ".jpg": "image/jpeg"}      # the Windows registry can hold wrong ones
# FIgLib folder names: 20200930_inMexico_lp-s-mobo-c = date, fire, camera and direction
SITES = {"bh": "Boucher Hill", "bm": "Big Black Mountain", "cp": "Cuyamaca Peak", "hp": "High Point", "lp": "Lyons Peak",
         "mlo": "Mt. Laguna Observatory", "pi": "Los Pinos", "sm": "Mt. San Miguel", "stgo": "Santiago Peak",
         "wilson": "Mt. Wilson Observatory"}
DIRECTIONS = {"n": "North", "s": "South", "e": "East", "w": "West"}


# --- packages --------------------------------------------------------------------------------------

def camera_name(folder_name):
    """("Lyons Peak South", "30 September 2020", "in Mexico") from a FIgLib folder name."""
    date, _, rest = folder_name.partition("_")
    fire, _, camera = rest.rpartition("_")
    parts = camera.split("-")
    place = SITES.get(parts[0], parts[0].upper()) + (f" {DIRECTIONS[parts[1]]}" if len(parts) > 1 and parts[1] in DIRECTIONS else "")
    day = datetime.strptime(date, "%Y%m%d")
    fire = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", fire)
    return place, f"{day.day} {day:%B %Y}", "" if fire.upper() == "FIRE" else fire


def write_jpeg(path, img, width=None, quality=82):
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tofile(str(path))     # imwrite fails on Turkish letters


def box_entry(row, shape):
    h, w = shape[:2]
    return {"box": [round(row.x1 / w, 4), round(row.y1 / h, 4), round(row.x2 / w, 4), round(row.y2 / h, 4)],
            "conf": round(float(row.yolo_conf), 2), "alarm": bool(row.alarm)}


def mark_old_places(shots, view):
    """Adds old=True to alarms after ignition where the same method already rang before the fire.

    Such an alarm says nothing about the fire, so the application does not count it as a find. The
    rule is the same for every method.
    """
    false = [b["box"] for s in shots if s["minute"] < 0 and not s["filling"] for b in s[view] if b["alarm"]]
    for shot in shots:
        for b in shot[view]:
            if shot["minute"] >= 0 and b["alarm"]:
                b["old"] = bool(false) and bool(memory.overlapping(b["box"], np.array(false)).any())


def build_camera(folder, out, model, thresholds, progress=lambda done, total: None):
    """Frames, thumbnails and difference pictures of one fire, and the entry for package.json."""
    frames = sequence_frames(folder)
    decisions = sequence_decisions(analyse_sequence(frames, model, progress), thresholds)
    place, date, fire = camera_name(Path(folder).resolve().name)
    entry = {"id": Path(folder).resolve().name, "place": place, "date": date, "fire": fire, "frames": []}
    recent = []
    for f in frames.itertuples():
        img = read_frame(f.path)
        write_jpeg(out / "frames" / f.rel_path, img, FRAME_W)
        write_jpeg(out / "thumbs" / f.rel_path, img, THUMB_W, 78)
        shot = {"file": f.rel_path, "minute": round(float(f.minute), 1), "filling": bool(f.position < memory.MEMORY_FRAMES),
                "yolo": [], "strict": [], "ours": []}
        for key, view in (("yolo", "tuned"), ("strict", "same_budget")):
            shot[key] = [box_entry(r, img.shape) for r in shown_boxes(decisions[view], f.rel_path, ours=False).itertuples()]
        for i, r in enumerate(shown_boxes(decisions["ours"], f.rel_path, ours=True).itertuples()):
            item = box_entry(r, img.shape)
            item["memory"] = round(float(r.memory), 2)
            if r.alarm:
                item["held"] = bool(r.novelty < thresholds["ours"])
            else:
                item["reason"] = no_alarm_reason(r, thresholds["ours"])
            panel = change_panel(img, recent, (r.x1, r.y1, r.x2, r.y2), PANEL)
            if panel is not None:
                item["ratio"] = round(panel[3], 1)
                item["panel"] = f"{Path(f.rel_path).stem}_{i}.jpg"
                write_jpeg(out / "panels" / item["panel"], np.hstack(panel[:3]), quality=88)
            shot["ours"].append(item)
        entry["frames"].append(shot)
        recent = (recent + [img])[-memory.MEMORY_FRAMES:]
    for view in ("yolo", "strict", "ours"):
        mark_old_places(entry["frames"], view)
    return entry


def fire_folders(paths):
    """The given FIgLib folders; a folder of folders stands for every fire inside it."""
    found = []
    for path in map(Path, paths):
        found += sorted(d for d in path.iterdir() if d.is_dir()) if path.is_dir() and not list_images(path) else [path]
    return found


def build_package(name, folders, title, model=None, out_dir=None):
    """outputs/demo/packages/<name>/package.json with the pictures of every fire next to it."""
    out, thresholds = Path(out_dir or PACKAGES_DIR) / name, sequence_thresholds()
    model = model or load_cpu_yolo()
    package = {"name": name, "title": title, "thresholds": {k: round(v, 2) for k, v in thresholds.items()},
               "memory_frames": memory.MEMORY_FRAMES,
               "pixel_ratio": memory.PIXEL_RATIO if memory.FINAL == "memory_full" else None, "cameras": []}
    for folder in folders:
        camera = Path(folder).resolve().name
        print(f"{camera} ...", flush=True)
        package["cameras"].append(build_camera(folder, out / camera, model, thresholds))
    (out / "package.json").write_text(json.dumps(package), encoding="utf-8")
    print(f"{len(folders)} fires -> {out}")
    return package


def quiz_questions():
    path = QUIZ_DIR / "quiz.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def list_packages():
    """Name, title and number of cameras of every package, in the order of the folder names."""
    found = []
    for path in sorted(PACKAGES_DIR.glob("*/package.json")):
        p = json.loads(path.read_text(encoding="utf-8"))
        found.append({"name": path.parent.name, "title": p["title"], "cameras": len(p["cameras"])})
    return found


# --- one photo -------------------------------------------------------------------------------------

def data_url(img, quality=85):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]).decode()


def heat(values, low, high):
    scaled = np.clip((values.astype(np.float32) - low) / max(high - low, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_CIVIDIS)


def photo_steps(img, box):
    """[(title, sentence, picture)] of the image processing steps around one box."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    wx1, wy1, wx2, wy2 = context_window(img.shape, (max(0, x1), max(0, y1), min(img.shape[1], x2), min(img.shape[0], y2)))
    window = img[wy1:wy2, wx1:wx2]
    gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sobel = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sat = cv2.cvtColor(window, cv2.COLOR_BGR2HSV)[..., 1]
    steps = [("The box", "What YOLO pointed at.", window),
             ("Edges", "Smoke blurs what is behind it.", heat(sobel, 0, float(np.percentile(sobel, 99)))),
             ("Haze", "Bright where the air is not clear.", heat(dark_channel(window), 0, 255)),
             ("Colour", "Smoke and cloud are pale, land is not.", heat(sat, 0, 255))]
    scale = 260 / max(window.shape[:2])
    size = (max(1, round(window.shape[1] * scale)), max(1, round(window.shape[0] * scale)))
    out = []
    for title, text, picture in steps:
        big = cv2.resize(picture, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        a, b = (round((x1 - wx1) * scale), round((y1 - wy1) * scale)), (round((x2 - wx1) * scale), round((y2 - wy1) * scale))
        cv2.rectangle(big, a, b, (255, 255, 255), 2)
        out.append({"title": title, "text": text, "image": data_url(big, 90)})
    return out


def analyse_photo(data, pipeline, cnn=None):
    """The answer for one uploaded photo as a JSON-ready dict; ValueError if it is not a photo.

    With cnn (crop_cnn.CropCNN) YOLO and the CNN decide together; without it the DIP verifier does.
    The reasons always come from the DIP verifier, because its features can be explained.
    """
    from visualize import predict_image
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise ValueError("This file is not a photo we can read. Use a JPEG or PNG.")
    if img.shape[1] > FRAME_W * 1.5:      # phone photos: the size the cameras deliver
        img = cv2.resize(img, (FRAME_W, round(img.shape[0] * FRAME_W / img.shape[1])), interpolation=cv2.INTER_AREA)
    table = predict_image(img, pipeline.yolo, pipeline.bundle)
    if cnn is not None and len(table):
        prob = cnn.prob(img, table[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float), table["yolo_conf"].to_numpy(dtype=float))
        table = table.assign(prob=prob, accepted=prob >= cnn.rule["threshold"])
    h, w = img.shape[:2]
    boxes = []
    for r in table.sort_values("yolo_conf", ascending=False).itertuples():
        box = (r.x1, r.y1, r.x2, r.y2)
        reasons = explain_candidate(img, box, r.yolo_conf, pipeline.bundle, top=5)
        boxes.append({"box": [r.x1 / w, r.y1 / h, r.x2 / w, r.y2 / h], "conf": round(float(r.yolo_conf), 2),
                      "prob": None if np.isnan(r.prob) else round(float(r.prob), 2), "smoke": bool(r.accepted),
                      "reasons": [{"name": PLAIN_NAMES.get(f, f), "push": round(c, 3)} for f, _, c in reasons],
                      "steps": photo_steps(img, box) if len(boxes) < 4 else []})
    answer = "smoke" if any(b["smoke"] for b in boxes) else "cloud" if boxes else "clear"
    needed = cnn.rule["threshold"] if cnn is not None else None
    return {"answer": answer, "needed": needed, "image": data_url(img), "width": w, "height": h, "boxes": boxes}


# --- server ----------------------------------------------------------------------------------------

class App:
    """The live part. The models load in the background, so the window opens at once."""

    def __init__(self, decision="equal_recall", pipeline=None):
        self.decision, self.pipeline, self.error, self.lock = decision, pipeline, None, threading.Lock()
        self.cnn = None

    def load(self):
        try:
            pipeline = Pipeline(load_cpu_yolo(), load_bundle(decision=self.decision))
            pipeline.yolo.predict(source=np.zeros((640, 640, 3), np.uint8), verbose=False)     # the first call is slow
            if (MODELS_DIR / crop_cnn.RULE_FILE).exists():
                self.cnn = crop_cnn.CropCNN()
            self.pipeline = pipeline
        except Exception as err:       # shown on the photo page; the packages work without the models
            self.error = f"The models did not load: {err}. Expected in {MODELS_DIR}."

    def state(self):
        return {"ready": self.pipeline is not None, "error": self.error, "packages": list_packages(),
                "samples": [p.name for p in list_images(SAMPLES_DIR)], "quiz": quiz_questions()}

    def photo(self, data):
        if self.pipeline is None:
            raise ValueError(self.error or "The models are still loading. Try again in a few seconds.")
        with self.lock:
            return analyse_photo(data, self.pipeline, self.cnn)


def safe_file(root, relative):
    """A file under root, or None: nothing outside the folder is ever served."""
    path = (root / relative).resolve()
    return path if path.is_file() and root.resolve() in path.parents else None


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def answer(self, code, body, kind="application/json; charset=utf-8", keep=False):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if keep else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path).lstrip("/") or "index.html"
            if path == "api/state":
                return self.answer(200, app.state())
            for prefix, root in (("packages/", PACKAGES_DIR), ("samples/", SAMPLES_DIR), ("quiz/", QUIZ_DIR), ("", WEB_DIR)):
                if path.startswith(prefix):
                    file = safe_file(root, path[len(prefix):])
                    break
            if file is None:
                return self.answer(404, {"error": f"{path} is missing"})
            kind = TYPES.get(file.suffix) or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            self.answer(200, file.read_bytes(), kind + ("; charset=utf-8" if kind.startswith("text/") else ""),
                        keep=file.suffix in IMAGE_SUFFIXES or file.suffix == ".woff2")

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if urlparse(self.path).path != "/api/photo":
                return self.answer(404, {"error": "unknown address"})
            if size > MAX_UPLOAD:
                return self.answer(413, {"error": "The photo is larger than 25 MB."})
            try:
                self.answer(200, app.photo(self.rfile.read(size)))
            except ValueError as err:
                self.answer(400, {"error": str(err)})

        def log_message(self, *_):
            pass
    return Handler


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        """A browser drops pictures it no longer needs; that is not worth a traceback."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def serve(decision="equal_recall", port=PORT, open_browser=True):
    app = App(decision)
    server = Server(("127.0.0.1", port), make_handler(app))      # this computer only
    threading.Thread(target=app.load, daemon=True).start()
    address = f"http://127.0.0.1:{port}"
    print(f"Smoke or Cloud is running at {address}   (F11: full screen, Ctrl+C here: stop)")
    if open_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", nargs="+", metavar=("NAME", "FOLDER"), help="compute a package from FIgLib folders")
    parser.add_argument("--title", help="title of the package")
    parser.add_argument("--decision", choices=DECISIONS, default="equal_recall", help="rule for single photos when there is no CNN")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.build:
        build_package(args.build[0], fire_folders(args.build[1:]), args.title or args.build[0])
    else:
        serve(args.decision, args.port, not args.no_browser)
