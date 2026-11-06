"""Hailo backends against a fake `hailo_platform` (no device, no HEF files, no network)."""

import gc
import json
import subprocess
import sys
import threading
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hailo_bringup import Bringup, compare_boxes  # noqa: E402

from core import hailo
from core.config import load_config
from core.detector import COCO80, HailoDetector, make_detector, parse_hailo_nms
from core.probe import HailoCLIPEmbedder, ProbeBackend
from core.types import Detection, VLMRequest
from core.vlm import EitherBackend, HailoVLMBackend, make_backend

DOG, COUCH, PERSON = COCO80.index("dog"), COCO80.index("couch"), COCO80.index("person")


# --------------------------------------------------------------------------- fake hailo_platform
class FakeIO:
    shape = (404,)  # flat, like the NMS output of the real model

    def __init__(self):
        self.buffer = None
        self.format = None

    def set_format_type(self, fmt):
        self.format = fmt

    def set_buffer(self, buf):
        if not buf.flags.writeable:  # the real binding raises this too
            raise ValueError("array is not writeable")
        self.buffer = buf

    def get_buffer(self):
        return self.buffer


class FakeBindings:
    def __init__(self):
        self._in, self._out = FakeIO(), FakeIO()

    def input(self):
        return self._in

    def output(self):
        return self._out


class FakeConfigured:
    def __init__(self, model):
        self.model = model

    def create_bindings(self):
        return FakeBindings()

    def run(self, bindings_list, timeout_ms):
        b = bindings_list[0]
        if b.output().buffer is None:  # the real run() fails the same way (hailort infer_model_api.cpp, run_async)
            raise RuntimeError("HAILO_NOT_FOUND: output buffer was not set")
        self.model.inputs.append(b.input().buffer)
        b.output().buffer = self.model.produce(b.input().buffer)


class FakeInferModel:
    def __init__(self, path, produce):
        self.path, self.produce, self.inputs = path, produce, []
        self._in, self._out = FakeIO(), FakeIO()
        self.batch = None

    def set_batch_size(self, n):
        self.batch = n

    def input(self):
        return self._in

    def output(self):
        return self._out

    def configure(self):
        return FakeConfigured(self)


class FakeVDevice:
    created: list = []

    @staticmethod
    def create_params():
        return types.SimpleNamespace(group_id="UNIQUE", scheduling_algorithm="ROUND_ROBIN")

    def __init__(self, params=None):
        self.params, self.released, self.models = params, 0, []
        FakeVDevice.created.append(self)

    def create_infer_model(self, path):
        model = FakeInferModel(path, self.produce_for(path))
        self.models.append(model)
        return model

    def produce_for(self, path):
        if "yolox" in path:
            return lambda _x: FakeVDevice.nms_output
        return lambda x: FakeVDevice.embedding_output(x)

    def release(self):
        self.released += 1

    nms_output: list = []
    embedding_output = staticmethod(lambda x: np.arange(1, 513, dtype=np.float32).reshape(1, 1, 512) * 3)


class FakeVLM:
    instances: list = []
    log: list = []
    reply = '{"decision": "suspect", "reason": "gripping the cushion"}<|im_end|>'

    def __init__(self, vdevice, hef_path, optimize_memory_on_device=False):
        self.vdevice, self.hef, self.optimize = vdevice, hef_path, optimize_memory_on_device
        self.released, self.calls = 0, []
        FakeVLM.instances.append(self)

    def input_frame_shape(self):
        return (336, 336, 3)

    def input_frame_format_type(self):
        return np.dtype("uint8")  # HailoRT 5.3.2 returns a numpy dtype, not a FormatType

    def clear_context(self):
        FakeVLM.log.append("clear")

    def generate_all(self, prompt, frames, **kw):
        FakeVLM.log.append("generate")
        assert all(f.flags.writeable for f in frames)
        assert kw.get("temperature", 1.0) > 0  # the real call fails with HAILO_INVALID_ARGUMENT otherwise
        self.calls.append((prompt, frames, kw))
        return FakeVLM.reply

    def release(self):
        self.released += 1


@pytest.fixture
def fake_hailo(monkeypatch):
    plat = types.ModuleType("hailo_platform")
    plat.__version__ = "5.5.0"
    plat.FormatType = types.SimpleNamespace(UINT8="UINT8", FLOAT32="FLOAT32")
    plat.VDevice = FakeVDevice
    genai = types.ModuleType("hailo_platform.genai")
    genai.VLM = FakeVLM
    plat.genai = genai
    monkeypatch.setitem(sys.modules, "hailo_platform", plat)
    monkeypatch.setitem(sys.modules, "hailo_platform.genai", genai)
    monkeypatch.setattr(hailo, "_vdevice", None)
    monkeypatch.setattr(hailo, "_settings", None)
    monkeypatch.setattr(hailo.atexit, "register", lambda fn: None)  # do not pile up exit hooks in the test run
    hailo.configure({})
    FakeVDevice.created, FakeVLM.instances, FakeVLM.log = [], [], []
    FakeVDevice.nms_output = [np.zeros((0, 5), np.float32) for _ in range(80)]
    FakeVDevice.embedding_output = staticmethod(lambda x: np.arange(1, 513, dtype=np.float32).reshape(1, 1, 512) * 3)
    FakeVLM.reply = '{"decision": "suspect", "reason": "gripping the cushion"}<|im_end|>'
    return plat


def nms(**per_class):
    out = [np.zeros((0, 5), np.float32) for _ in range(80)]
    for cid, rows in per_class.items():
        out[int(cid[1:])] = np.array(rows, np.float32)
    return out


# --------------------------------------------------------------------------- parse_hailo_nms
def test_nms_axis_order_and_scale_back_to_original():
    # [y_min, x_min, y_max, x_max, score], normalised to 640; 1280x960 image -> letterbox ratio 0.5
    by_class = nms(c16=[[0.1, 0.2, 0.5, 0.6, 0.9]])
    boxes, scores, classes = parse_hailo_nms(by_class, 0.5, (960, 1280, 3), [DOG], 0.35)
    assert boxes[0] == pytest.approx([0.2 * 640 / 0.5, 0.1 * 640 / 0.5, 0.6 * 640 / 0.5, 0.5 * 640 / 0.5])  # x1 y1 x2 y2
    assert scores[0] == pytest.approx(0.9) and classes.tolist() == [DOG]


def test_nms_clips_to_unit_range_then_to_image():
    by_class = nms(c16=[[-0.2, -0.1, 1.3, 1.1, 0.8]])  # HailoRT does not clip
    boxes, _, _ = parse_hailo_nms(by_class, 1.0, (480, 640, 3), [DOG], 0.35)
    assert boxes[0] == pytest.approx([0, 0, 640, 480])  # 1.0 * 640 / 1.0 = 640 wide, but the image is 480 tall
    # the tall letterbox pad area (y > image height) must never leak into the result
    boxes, _, _ = parse_hailo_nms(nms(c16=[[0.0, 0.0, 1.0, 1.0, 0.8]]), 0.5, (400, 600, 3), [DOG], 0.35)
    assert boxes[0] == pytest.approx([0, 0, 600, 400])


def test_nms_class_filter_and_score_threshold():
    by_class = nms(c0=[[0, 0, .5, .5, .9]], c16=[[0, 0, .5, .5, .9], [.1, .1, .4, .4, .2]], c57=[[0, 0, .5, .5, .6]])
    boxes, scores, classes = parse_hailo_nms(by_class, 1.0, (640, 640, 3), [DOG, COUCH], 0.35)
    assert sorted(classes.tolist()) == [DOG, COUCH]  # person dropped
    assert len(boxes) == 2 and (scores >= 0.35).all()  # the 0.2 dog dropped
    empty = parse_hailo_nms(nms(), 1.0, (640, 640, 3), [DOG], 0.35)
    assert empty[0].shape == (0, 4) and len(empty[1]) == 0 and len(empty[2]) == 0


# --------------------------------------------------------------------------- HailoDetector
def test_detector_feeds_rgb_uint8_and_tracks_only_dogs(fake_hailo):
    FakeVDevice.nms_output = nms(c16=[[0.1, 0.2, 0.5, 0.6, 0.9]], c57=[[0.5, 0.1, 0.9, 0.9, 0.7]], c0=[[0, 0, 1, 1, .9]])
    det = HailoDetector("models/hailo/yolox_l_leaky.hef", ["dog"], 0.35, ["couch"], {})
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = (10, 20, 30)  # BGR
    for _ in range(2):  # a track is confirmed from the second frame on in some tracker settings
        dets = det.detect(img)
    fed = fake_hailo.VDevice.created[0].models[0].inputs[-1]
    assert fed.shape == (640, 640, 3) and fed.dtype == np.uint8
    assert fed[0, 0].tolist() == [30, 20, 10]  # RGB: the BGR input with R and B swapped
    assert (fed[600, 0] == 114).all()  # padding below the image, image pasted top-left
    by_name = {d.class_name: d for d in dets}
    assert set(by_name) == {"dog", "couch"}  # person is not a wanted class
    assert by_name["dog"].track_id is not None and by_name["couch"].track_id is None
    assert by_name["dog"].bbox == pytest.approx((128, 64, 384, 320), abs=2)
    assert det.detect_once(img)[0].track_id is None
    model = fake_hailo.VDevice.created[0].models[0]
    assert (model.input().format, model.output().format, model.batch) == ("UINT8", "FLOAT32", 1)


def test_detector_rejects_unknown_class(fake_hailo):
    with pytest.raises(ValueError):
        HailoDetector("x.hef", ["unicorn"])


def test_make_detector_hailo(fake_hailo):
    cfg = {"backend": "hailo", "target_classes": ["dog"], "context_classes": ["couch"], "min_score": 0.35,
           "hailo": {"hef": "models/hailo/yolox_l_leaky.hef", "tracker": {"track_buffer": 5}}}
    det = make_detector(cfg)
    assert isinstance(det, HailoDetector) and det.class_ids == [DOG, COUCH]
    assert Path(fake_hailo.VDevice.created[0].models[0].path).as_posix().endswith("models/hailo/yolox_l_leaky.hef")


# --------------------------------------------------------------------------- HailoCLIPEmbedder
def test_clip_resizes_whole_image_without_center_crop(fake_hailo):
    emb = HailoCLIPEmbedder("clip.hef")
    img = Image.new("RGB", (200, 100), (128, 128, 128))
    img.paste((255, 0, 0), (0, 0, 40, 100))      # left fifth red
    img.paste((0, 0, 255), (160, 0, 200, 100))   # right fifth blue
    out = emb.embed([img, img.convert("L")])
    fed = fake_hailo.VDevice.created[0].models[0].inputs
    assert fed[0].shape == (224, 224, 3) and fed[0].dtype == np.uint8 and fed[0].max() > 200  # 0-255, no mean/std
    assert fed[0][112, 3, 0] > 200 and fed[0][112, 3, 2] < 60      # red survived at the left edge: no crop
    assert fed[0][112, 220, 2] > 200 and fed[0][112, 220, 0] < 60  # blue survived at the right edge
    assert fed[1].shape == (224, 224, 3)  # grayscale input is converted to RGB
    assert out.shape == (2, 512) and out.dtype == np.float32
    assert np.linalg.norm(out, axis=1) == pytest.approx([1.0, 1.0])  # L2-normalised on the host
    expected = np.arange(1, 513, dtype=np.float32)
    assert out[0] == pytest.approx(expected / np.linalg.norm(expected), rel=1e-5)
    assert emb.embed([]).shape == (0, 512)


# --------------------------------------------------------------------------- HailoVLMBackend
def vlm_request(n=1):
    return VLMRequest(tuple(Image.new("RGB", (300, 200), (i * 40, 0, 0)) for i in range(n)), "Is it chewing?", 48)


def test_vlm_multi_image_prompt_and_clear_context_every_call(fake_hailo):
    backend = HailoVLMBackend("q.hef")
    res = backend.infer(vlm_request(3))
    backend.infer(vlm_request(1))
    vlm = FakeVLM.instances[0]
    prompt, frames, kw = vlm.calls[0]
    content = prompt[0]["content"]
    assert sum(c["type"] == "image" for c in content) == 3 == len(frames)
    assert content[-1] == {"type": "text", "text": "Is it chewing?"}
    assert all(f.shape == (336, 336, 3) and f.dtype == np.uint8 for f in frames)
    assert frames[1][0, 0].tolist() == [40, 0, 0]  # RGB order kept
    assert kw["max_generated_tokens"] == 48 and kw["do_sample"] is False
    assert FakeVLM.log == ["clear", "generate", "clear", "generate"]
    assert (res.decision, res.reason, res.source) == ("suspect", "gripping the cushion", "vlm")
    assert "<|im_end|>" not in res.raw_text and res.elapsed_ms >= 0
    assert sum(c["type"] == "image" for c in vlm.calls[1][0][0]["content"]) == 1


def test_vlm_loaded_eagerly_and_close_releases(fake_hailo):
    hailo.configure({"optimize_memory_on_device": True})
    backend = HailoVLMBackend("q.hef", optimize_memory_on_device=True)
    assert len(FakeVLM.instances) == 1 and FakeVLM.instances[0].optimize is True
    assert FakeVLM.instances[0].vdevice is hailo.shared_vdevice()
    backend.close()
    assert FakeVLM.instances[0].released == 1
    backend.close()  # idempotent
    assert FakeVLM.instances[0].released == 1


def test_vlm_on_demand_unloads_when_idle_and_reloads(fake_hailo):
    now = [100.0]
    backend = HailoVLMBackend("q.hef", on_demand=True, idle_unload_s=30, clock=lambda: now[0])
    assert FakeVLM.instances == []  # nothing loaded yet
    backend.infer(vlm_request())
    assert len(FakeVLM.instances) == 1
    now[0] += 10
    backend.infer(vlm_request())  # within the idle window: same model
    assert len(FakeVLM.instances) == 1 and FakeVLM.instances[0].released == 0
    now[0] += 31
    assert backend.maybe_unload() is True and FakeVLM.instances[0].released == 1  # freed while idle
    backend.infer(vlm_request())
    assert len(FakeVLM.instances) == 2  # reloaded on demand
    now[0] += 100
    backend.infer(vlm_request())  # lazy check inside infer: release, then load a fresh one
    assert len(FakeVLM.instances) == 3 and FakeVLM.instances[1].released == 1
    backend.close()
    assert FakeVLM.instances[2].released == 1


# --------------------------------------------------------------------------- shared vdevice
def test_shared_vdevice_created_once_and_not_released_by_default(fake_hailo):
    seen = []
    threads = [threading.Thread(target=lambda: seen.append(hailo.shared_vdevice())) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(FakeVDevice.created) == 1 and all(v is seen[0] for v in seen)
    assert seen[0].params.group_id == "SHARED" and seen[0].params.scheduling_algorithm == "ROUND_ROBIN"
    hailo.release_vdevice()  # release_on_exit = false
    assert seen[0].released == 0 and hailo.shared_vdevice() is seen[0]


def test_release_when_enabled_then_recreated(fake_hailo):
    hailo.configure({"release_on_exit": True})
    first = hailo.shared_vdevice()
    hailo.release_vdevice()
    assert first.released == 1
    assert hailo.shared_vdevice() is not first and len(FakeVDevice.created) == 2
    hailo.configure({})
    second = hailo.shared_vdevice()
    hailo.release_vdevice(force=True)
    assert second.released == 1


def test_backends_share_one_vdevice(fake_hailo):
    HailoDetector("yolox.hef")
    HailoCLIPEmbedder("clip.hef")
    HailoVLMBackend("q.hef")
    assert len(FakeVDevice.created) == 1 and len(FakeVDevice.created[0].models) == 2


# --------------------------------------------------------------------------- make_backend
def test_make_backend_hailo_runtime(fake_hailo, tmp_path):
    clf = tmp_path / "clf.json"
    clf.write_text(json.dumps({"threshold": 0.5, "bias": 0.0, "weights": [0.01] * 512,
                               "embedding_model": "hailo/clip_vit_b_16_image_encoder"}))
    cfg = {"backend": "hailo", "classifier": str(clf)}
    vlm = make_backend(cfg)
    assert isinstance(vlm, HailoVLMBackend) and vlm.on_demand is False
    probe = make_backend({**cfg, "backend": "probe", "runtime": "hailo"})
    assert isinstance(probe, ProbeBackend) and isinstance(probe.embedder, HailoCLIPEmbedder)
    either = make_backend({**cfg, "backend": "either", "runtime": "hailo"})
    assert isinstance(either, EitherBackend)
    assert isinstance(either.probe.embedder, HailoCLIPEmbedder) and isinstance(either.vlm, HailoVLMBackend)
    assert either.probe.infer(vlm_request()).decision in ("suspect", "normal")
    with pytest.raises(ValueError, match="runtime"):
        make_backend({"backend": "either", "runtime": "tpu"})


def test_make_backend_on_demand_setting(fake_hailo):
    hailo.configure({"vlm_on_demand": True, "idle_unload_s": 5.0})
    backend = make_backend({"backend": "hailo"})
    assert backend.on_demand and backend.idle_unload_s == 5.0 and FakeVLM.instances == []


def test_default_config_values():
    from core.config import load_config

    cfg = load_config()
    assert cfg["detector"]["backend"] == "yolox" and cfg["vlm"]["backend"] == "mlx"
    assert cfg["vlm"]["runtime"] == "mlx"
    assert cfg["hailo"] == hailo.DEFAULTS and cfg["detector"]["hailo"]["hef"].startswith("models/hailo/")


# --------------------------------------------------------------------------- no hailo_platform on this machine
def test_core_modules_import_without_hailo_platform():
    src = Path(__file__).resolve().parents[1] / "src"
    code = ("import sys; sys.modules['hailo_platform'] = None  # makes any import of it raise ImportError\n"
            "import core.detector, core.vlm, core.probe, core.hailo\n"
            "assert sys.modules['hailo_platform'] is None")
    done = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(src), "PATH": ""},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# --------------------------------------------------------------------------- scripts/hailo_bringup.py
class FakeDevice:
    found = ["usb-0"]

    @staticmethod
    def scan():
        return FakeDevice.found


class FakeHEF:
    def __init__(self, path):
        self.path = path

    def get_input_vstream_infos(self):
        return [types.SimpleNamespace(name="input_layer1", shape=(640, 640, 3))]

    def get_output_vstream_infos(self):
        return [types.SimpleNamespace(name="nms1", shape=(80, 5, 100))]


@pytest.fixture
def bringup(fake_hailo, tmp_path):
    fake_hailo.Device, fake_hailo.HEF = FakeDevice, FakeHEF
    FakeDevice.found = ["usb-0"]
    for name in ("yolox_l_leaky.hef", "vlm.hef", "clip.hef"):
        (tmp_path / name).write_bytes(b"hef")
    cfg = load_config()
    cfg["detector"].update(backend="hailo", hailo={"hef": str(tmp_path / "yolox_l_leaky.hef")})
    cfg["vlm"].update(hailo_hef=str(tmp_path / "vlm.hef"), hailo_clip_hef=str(tmp_path / "clip.hef"))
    FakeVLM.reply = '{"decision": "normal", "reason": "resting"}'
    return cfg


def statuses(steps):
    return {s.name: s.status for s in steps}


def test_bringup_all_checks_pass_on_a_healthy_device(bringup):
    got = statuses(Bringup(bringup, None, concurrent_s=0.05).run())
    assert got.pop("detector vs ONNX") == "SKIP" and got.pop("release") == "SKIP"  # no --image, no --release-test
    assert set(got.values()) == {"PASS"}


def test_bringup_reports_a_missing_device_and_skips_what_needs_it(bringup):
    FakeDevice.found = []
    got = statuses(Bringup(bringup, None, concurrent_s=0.05).run())
    assert got["device found"] == "FAIL"
    assert got["detector load"] == got["VLM verdicts"] == got["CLIP embedding"] == "SKIP"


def test_bringup_keeps_going_without_the_clip_hef(bringup, tmp_path):
    (tmp_path / "clip.hef").unlink()
    got = statuses(Bringup(bringup, None, concurrent_s=0.05).run())
    assert got["clip HEF"] == "FAIL" and got["CLIP embedding"] == "SKIP"
    assert got["VLM verdicts"] == got["detector during VLM"] == "PASS"


def test_bringup_flags_an_unexpected_nms_layout(bringup):
    FakeVDevice.nms_output = np.zeros((100, 6), np.float32)
    assert statuses(Bringup(bringup, None, concurrent_s=0.05).run())["detector output layout"] == "FAIL"


def test_bringup_suggests_on_demand_when_the_vlm_does_not_fit(bringup, monkeypatch):
    def out_of_memory(*_a, **_k):
        raise RuntimeError("HAILO_OUT_OF_HOST_MEMORY")

    monkeypatch.setattr(FakeVLM, "__init__", out_of_memory)
    runner = Bringup(bringup, None, concurrent_s=0.05)
    got = statuses(runner.run())
    assert got["detector load"] == "PASS" and got["VLM load beside detector"] == "FAIL"
    assert "vlm_on_demand" in runner.advice()[0]


def test_bringup_flags_a_vlm_that_is_not_336(bringup, monkeypatch):
    monkeypatch.setattr(FakeVLM, "input_frame_shape", lambda self: (448, 448, 3))
    assert statuses(Bringup(bringup, None, concurrent_s=0.05).run())["VLM load beside detector"] == "FAIL"


def test_compare_boxes_needs_the_same_class_in_the_same_place():
    dog = Detection(bbox=(0, 0, 100, 100), score=0.9, class_name="dog")
    assert compare_boxes([dog], [dog])["matched"] == 1
    swapped = Detection(bbox=(200, 200, 300, 300), score=0.9, class_name="dog")
    couch = Detection(bbox=(0, 0, 100, 100), score=0.9, class_name="couch")
    assert compare_boxes([dog], [swapped, couch])["matched"] == 0


def test_vlm_refuses_a_frame_type_it_cannot_send(fake_hailo, monkeypatch):
    monkeypatch.setattr(FakeVLM, "input_frame_format_type", lambda self: np.dtype("float32"))
    with pytest.raises(ValueError, match="float32"):
        HailoVLMBackend("vlm.hef")


@pytest.mark.parametrize("release_on_exit,survives", [(False, True), (True, False)])
def test_vdevice_finalizer_only_runs_when_release_is_allowed(fake_hailo, release_on_exit, survives):
    hailo.configure({"release_on_exit": release_on_exit})
    ref = weakref.ref(hailo.shared_vdevice())
    FakeVDevice.created.clear()  # only hailo._vdevice (and the deliberate extra reference) is left
    hailo._vdevice = None
    gc.collect()
    assert (ref() is not None) is survives


def test_bringup_does_not_blame_memory_for_a_format_error(bringup, monkeypatch):
    monkeypatch.setattr(FakeVLM, "input_frame_shape", lambda self: (448, 448, 3))
    runner = Bringup(bringup, None, concurrent_s=0.05)
    runner.run()
    assert runner.advice() == []


def test_hailo_yes_no_style_maps_the_reply(fake_hailo):
    FakeVLM.reply = "No. The dog<|im_end|>"
    backend = HailoVLMBackend("vlm.hef", prompt_style="yes_no")
    image = Image.new("RGB", (64, 48))
    assert backend.infer(VLMRequest(images=(image,), prompt="p", max_new_tokens=3)).decision == "normal"


def test_make_backend_passes_the_prompt_style(fake_hailo):
    FakeVLM.reply = "Yes"
    backend = make_backend({"backend": "hailo", "prompt_style": "yes_no"})
    image = Image.new("RGB", (64, 48))
    assert backend.infer(VLMRequest(images=(image,), prompt="p", max_new_tokens=3)).decision == "suspect"


def test_bringup_fails_a_prompt_that_ignores_the_image(bringup):
    FakeVLM.reply = '{"decision": "suspect", "reason": "copied"}'  # what the JSON prompt does on the quantised VLM
    got = statuses(Bringup(bringup, None, concurrent_s=0.05).run())
    assert got["VLM verdicts"] == "PASS" and got["VLM on blank frames"] == "FAIL"
