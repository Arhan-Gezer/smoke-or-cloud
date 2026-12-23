import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

import web_demo
from demo import Pipeline
from dip_features import FEATURE_NAMES
from test_demo import HILL, SMOKE, THRESHOLDS, FrameYolo, write_sequence
from test_visualize import FakeModel, FakeYolo, scene


def jpeg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


def fake_pipeline(boxes=((280, 100, 360, 220),), conf=(0.7,), threshold=0.0):
    bundle = {"tag": "with_conf", "model": FakeModel(), "feature_cols": ["yolo_conf"] + FEATURE_NAMES,
              "threshold": threshold, "cascade": None}
    return Pipeline(FakeYolo([list(b) for b in boxes], list(conf)), bundle)


def test_camera_name():
    assert web_demo.camera_name("20241007_Posta3Fire_pi-e-mobo-c") == ("Los Pinos East", "7 October 2024", "Posta3 Fire")
    assert web_demo.camera_name("20161113_FIRE_bm-w-mobo-c") == ("Big Black Mountain West", "13 November 2016", "")
    assert web_demo.camera_name("20200101_X_zz-n-mobo-c")[0] == "ZZ North"           # unknown site: its code


def test_a_folder_of_fires_stands_for_all_of_them(tmp_path):
    for name in ("b_fire", "a_fire"):
        write_sequence(tmp_path / name, [0])
    assert [f.name for f in web_demo.fire_folders([tmp_path])] == ["a_fire", "b_fire"]
    assert web_demo.fire_folders([tmp_path / "a_fire"]) == [tmp_path / "a_fire"]


def test_alarms_at_an_old_false_place_are_marked():
    def shot(minute, box, filling=False):
        return {"minute": minute, "filling": filling, "yolo": [{"box": box, "alarm": True}]}
    hill, smoke, early = [.7, .4, .8, .5], [.1, .1, .2, .2], [.4, .4, .5, .5]
    shots = [shot(-40, early, filling=True), shot(-20, hill), shot(1, hill), shot(5, smoke), shot(9, early)]
    web_demo.mark_old_places(shots, "yolo")
    assert [s["yolo"][0].get("old") for s in shots] == [None, None, True, False, False]


@pytest.fixture
def package(tmp_path, monkeypatch):
    folder = write_sequence(tmp_path / "20200930_görüntüFire_lp-s-mobo-c")
    model = FrameYolo([[(HILL, 0.6)] for _ in range(8)] + [[(HILL, 0.6), (SMOKE, 0.5)], [(HILL, 0.6), (SMOKE, 0.18)]])
    monkeypatch.setattr(web_demo, "sequence_thresholds", lambda: THRESHOLDS)
    monkeypatch.setattr(web_demo, "PACKAGES_DIR", tmp_path / "packages")
    monkeypatch.setattr(web_demo, "SAMPLES_DIR", tmp_path / "photos")
    monkeypatch.setattr(web_demo, "QUIZ_DIR", tmp_path / "quiz")
    web_demo.build_package("one", [folder], "One hill", model)
    return tmp_path / "packages"


def test_package_holds_the_decisions_of_memory_py(package):
    p = json.loads((package / "one" / "package.json").read_text(encoding="utf-8"))
    frames, folder = p["cameras"][0]["frames"], package / "one" / p["cameras"][0]["id"]
    assert p["title"] == "One hill" and [f["filling"] for f in frames[:4]] == [True, True, True, False]
    before = [f for f in frames if f["minute"] < 0 and not f["filling"]]
    assert all(b["alarm"] for f in before for b in f["yolo"]) and not any(b["alarm"] for f in before for b in f["ours"])
    assert {b["reason"] for f in before for b in f["ours"]} == {"seen before"}
    after = [b for b in frames[-2]["ours"] if b["alarm"]]
    assert len(after) == 1 and after[0]["held"] is False and after[0]["old"] is False and after[0]["memory"] == 0
    assert [b["old"] for b in frames[-3]["yolo"]] == [True]                          # YOLO still rings for the hill
    assert (folder / "panels" / after[0]["panel"]).exists()
    assert all((folder / kind / f["file"]).exists() for kind in ("frames", "thumbs") for f in frames)
    assert web_demo.list_packages() == [{"name": "one", "title": "One hill", "cameras": 1}]


def test_photo_answers():
    smoke = web_demo.analyse_photo(jpeg(scene()), fake_pipeline())
    assert smoke["answer"] == "smoke" and len(smoke["boxes"]) == 1 and len(smoke["boxes"][0]["steps"]) == 4
    assert all(0 <= v <= 1 for v in smoke["boxes"][0]["box"]) and smoke["image"].startswith("data:image/jpeg")
    assert web_demo.analyse_photo(jpeg(scene()), fake_pipeline(threshold=1.1))["answer"] == "cloud"
    assert web_demo.analyse_photo(jpeg(scene()), fake_pipeline(boxes=(), conf=()))["answer"] == "clear"
    json.dumps(smoke)                                                                 # no numpy types left
    for broken in (b"", b"not a photo"):
        with pytest.raises(ValueError, match="JPEG or PNG"):
            web_demo.analyse_photo(broken, fake_pipeline())


def test_the_cnn_decides_when_it_is_there():
    class Cnn:
        rule = {"threshold": 0.5}

        def prob(self, img, boxes, yolo_conf):
            return np.full(len(boxes), self.answer)
    cnn = Cnn()
    for cnn.answer, expected in ((0.9, "smoke"), (0.1, "cloud")):
        result = web_demo.analyse_photo(jpeg(scene()), fake_pipeline(), cnn)
        assert result["answer"] == expected and result["boxes"][0]["prob"] == cnn.answer
    assert web_demo.analyse_photo(jpeg(scene()), fake_pipeline(boxes=(), conf=()), cnn)["answer"] == "clear"


def test_large_photos_are_reduced():
    big = cv2.resize(scene(), (4000, 2400))
    assert web_demo.analyse_photo(jpeg(big), fake_pipeline(boxes=(), conf=()))["width"] == web_demo.FRAME_W


def test_safe_file_stays_in_its_folder(tmp_path):
    root = tmp_path / "web"
    root.mkdir()
    (root / "a.txt").write_text("a")
    (tmp_path / "secret.txt").write_text("s")
    assert web_demo.safe_file(root, "a.txt") and web_demo.safe_file(root, "../secret.txt") is None
    assert web_demo.safe_file(root, "missing.txt") is None and web_demo.safe_file(root, "") is None


@pytest.fixture
def address(package):
    app = web_demo.App(pipeline=fake_pipeline())
    server = ThreadingHTTPServer(("127.0.0.1", 0), web_demo.make_handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", app
    server.shutdown()
    server.server_close()


def get(url, data=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, data=data)) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_server(address):
    url, app = address
    assert b"Smoke or Cloud" in get(url + "/")[1]
    for name in ("style.css", "app.js", "fonts/barlow-latin-400-normal.woff2", "packages/one/package.json"):
        assert get(f"{url}/{name}")[0] == 200, name
    state = json.loads(get(url + "/api/state")[1])
    assert state["ready"] and state["samples"] == [] and state["quiz"] == [] and len(state["packages"]) == 1
    assert get(url + "/packages/../secret")[0] == 404 and get(url + "/%2e%2e/src/config.py")[0] == 404
    code, body = get(url + "/api/photo", jpeg(scene()))
    assert code == 200 and json.loads(body)["answer"] == "smoke"
    assert get(url + "/api/photo", b"x")[0] == 400
    app.pipeline = None
    code, body = get(url + "/api/photo", jpeg(scene()))
    assert code == 400 and "loading" in json.loads(body)["error"]


def test_the_page_uses_nothing_from_the_network():
    for name in ("index.html", "style.css", "app.js"):
        text = (web_demo.WEB_DIR / name).read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text, name
