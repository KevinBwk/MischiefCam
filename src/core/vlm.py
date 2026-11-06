"""VLM backends behind one thin interface.

Mac (Stage I): mlx-vlm running Qwen2-VL-2B.
Hailo (Stage II): hailo_platform.genai.VLM — Hailo's model table lists
only C++/Python APIs for its VLMs (not hailo-ollama), so the pipeline never
assumes an HTTP server.
"""

from __future__ import annotations

import json
import re
import time
from typing import Protocol

from .types import Decision, VLMRequest, VLMResult

DECISIONS: tuple[Decision, ...] = ("suspect", "normal", "insufficient")

PROMPT_TEMPLATE = (
    "You are checking a still frame from a fixed home camera. "
    "Focus on the dog and the {target}.\n"
    "Reply with JSON only, no other text: "
    '{{"decision": "suspect" | "normal" | "insufficient", "reason": "<at most 12 words>"}}\n'
    "- suspect: the dog's mouth is on the {target} and it is biting or chewing it.\n"
    "- normal: the dog is not chewing the {target} (resting, walking, sniffing, licking itself, "
    "or chewing its own toy elsewhere).\n"
    "- insufficient: the dog's mouth or the {target} is not clearly visible."
)


MULTI_FRAME_TEMPLATE = (
    "You are checking {n} frames from a fixed home camera, in time order, about {gap:.1f} s apart. "
    "Focus on the dog and the {target}.\n"
    "Reply with JSON only, no other text: "
    '{{"decision": "suspect" | "normal" | "insufficient", "reason": "<at most 12 words>"}}\n'
    "- suspect: in these frames the dog's mouth is on the {target} and it is biting, chewing or tugging it.\n"
    "- normal: the dog is not chewing the {target} (resting, walking, sniffing, licking itself, "
    "or chewing its own toy or something lying on the floor).\n"
    "- insufficient: the dog's mouth or the {target} is not clearly visible in any frame."
)


# The quantised Hailo VLM copies the first option of the JSON prompts whatever the image shows, even on a black
# frame, but a plain question does depend on the image (docs/STAGE2_PORT.md). No "insufficient" answer exists here.
YES_NO_TEMPLATE = "Is a dog biting a {target} in this image? Answer yes or no."
YES_NO_MULTI_FRAME_TEMPLATE = "Is a dog biting a {target} in any of these {n} images? Answer yes or no."


def build_prompt(target: str, n_frames: int = 1, gap_s: float = 0.5, style: str = "json") -> str:
    if style == "yes_no":
        if n_frames <= 1:
            return YES_NO_TEMPLATE.format(target=target)
        return YES_NO_MULTI_FRAME_TEMPLATE.format(target=target, n=n_frames)
    if n_frames <= 1:
        return PROMPT_TEMPLATE.format(target=target)
    return MULTI_FRAME_TEMPLATE.format(target=target, n=n_frames, gap=gap_s)


# Visual assessment shown on an alert card after the classifier fired. Deliberately not told that an alert
# happened (so it cannot just agree) and asked for visible evidence only; independent of the alert decision.
EXPLAIN_TEMPLATE = (
    "You are looking at a still frame from a fixed home camera showing a dog near a {target}.\n"
    "Describe only what is visible. Do not guess motion from a single image.\n"
    "Reply with JSON only, no other text:\n"
    '{{"assessment": "suspect" | "normal" | "insufficient", '
    '"mouth_visibility": "clear" | "partial" | "hidden" | "unknown", '
    '"contact": "sofa" | "toy" | "other" | "none" | "unclear", '
    '"limitation": "none" | "occlusion" | "blur" | "crop" | "other" | "unknown", '
    '"observation": "<at most 12 words, visible evidence only>"}}\n'
    "- assessment suspect: visible evidence that the dog is biting, gripping or tugging the {target}'s "
    "material; normal: visibly not doing that; insufficient: you cannot tell. Teeth merely near or "
    "touching the {target} is not enough for suspect.\n"
    "- contact: what the dog's mouth is touching. Cushions and throw pillows on the {target} count as "
    "\"sofa\"; a toy, bone or scrap of cloth counts as \"toy\" or \"other\", even when it lies on the {target}."
)
EXPLANATION_FIELDS = {
    "assessment": DECISIONS,
    "mouth_visibility": ("clear", "partial", "hidden", "unknown"),
    "contact": ("sofa", "toy", "other", "none", "unclear"),
    "limitation": ("none", "occlusion", "blur", "crop", "other", "unknown"),
}


def build_explain_prompt(target: str) -> str:
    return EXPLAIN_TEMPLATE.format(target=target)


def parse_explanation(text: str) -> dict:
    """Validate the explanation JSON. Unknown/missing values become the field's "don't know" value;
    unparseable output gives assessment "insufficient" and ok=False."""
    out = {"assessment": "insufficient", "mouth_visibility": "unknown", "contact": "unclear",
           "limitation": "unknown", "observation": "", "ok": False}
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        return out
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return out
    for key, allowed in EXPLANATION_FIELDS.items():
        value = str(data.get(key, "")).strip().lower()
        if value in allowed:
            out[key] = value
    out["observation"] = " ".join(str(data.get("observation", "")).split()[:12])
    out["ok"] = True
    return out


def parse_decision(text: str) -> tuple[Decision, str]:
    """Extract (decision, reason) from model output. Unparseable output -> insufficient.

    Accepts the requested JSON, JSON cut off by max_new_tokens once the decision is out (the UGen300
    config keeps replies short because the VLM blocks the chip), or an answer that starts with a label
    (small VLMs often reply with just "suspect"). Anything else is treated as insufficient.
    """
    bare = text.strip().strip(".!\"'`").strip().lower()
    if bare in DECISIONS:
        return bare, ""  # type: ignore[return-value]
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            decision = str(data.get("decision", "")).strip().lower()
            if decision in DECISIONS:
                return decision, str(data.get("reason", "")).strip()  # type: ignore[return-value]
        except json.JSONDecodeError:
            pass
    labels = "|".join(DECISIONS)
    match = re.search(rf'"decision"\s*:\s*"({labels})"', text, flags=re.IGNORECASE) \
        or re.match(rf"\W*({labels})\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower(), ""  # type: ignore[return-value]
    return "insufficient", "unparseable output"


def parse_yes_no(text: str) -> tuple[Decision, str]:
    """Answer to a yes / no prompt: yes -> suspect, no -> normal, anything else -> insufficient."""
    match = re.match(r"\W*(yes|no)\b", text, flags=re.IGNORECASE)
    if not match:
        return "insufficient", "unparseable output"
    return ("suspect" if match.group(1).lower() == "yes" else "normal"), ""


class VLMBackend(Protocol):
    def infer(self, request: VLMRequest) -> VLMResult: ...

    def close(self) -> None: ...


class FakeVLMBackend:
    """Deterministic backend for tests and dry runs."""

    def __init__(self, reply: str = '{"decision": "suspect", "reason": "fake backend"}', delay_s: float = 0.0):
        self.reply = reply
        self.delay_s = delay_s
        self.calls = 0

    def infer(self, request: VLMRequest) -> VLMResult:
        self.calls += 1
        t0 = time.perf_counter()
        if self.delay_s:
            time.sleep(self.delay_s)
        decision, reason = parse_decision(self.reply)
        ms = (time.perf_counter() - t0) * 1000
        return VLMResult(decision, self.reply, ms, reason, timings={"fake": ms})

    def close(self) -> None:
        pass


class MLXVLMBackend:
    """Qwen2-VL-2B (4-bit) via mlx-vlm on Apple Silicon. Loads the model once."""

    def __init__(self, model_id: str):
        from mlx_vlm import load  # imported lazily: only available on Apple Silicon
        from mlx_vlm.prompt_utils import apply_chat_template

        self._apply_chat_template = apply_chat_template
        self.model, self.processor = load(model_id)
        self.config = self.model.config

    def infer(self, request: VLMRequest) -> VLMResult:
        from mlx_vlm import generate

        t0 = time.perf_counter()
        images = list(request.images)
        prompt = self._apply_chat_template(self.processor, self.config, request.prompt, num_images=len(images))
        out = generate(
            self.model,
            self.processor,
            prompt,
            images,
            max_tokens=request.max_new_tokens,
            temperature=0.0,
            verbose=False,
        )
        text = getattr(out, "text", out)  # newer mlx-vlm returns a GenerationResult
        decision, reason = parse_decision(text)
        ms = (time.perf_counter() - t0) * 1000
        return VLMResult(decision, text, ms, reason, source="vlm", timings={"qwen": ms})

    def close(self) -> None:
        pass


class TorchVLMBackend:
    """Qwen2-VL-2B-Instruct via transformers on an NVIDIA GPU, for development on hosts without MLX.

    Uses the Hugging Face float16 weights, not the 4-bit MLX or A8W4 Hailo ones, so verdicts can differ from both.
    """

    def __init__(self, model_id: str, input_size: int = 336, revision: str | None = None):
        import torch  # imported lazily: not part of the default install
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        pixels = input_size * input_size
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision,
                                                       size={"shortest_edge": pixels, "longest_edge": pixels})
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision, dtype=torch.float16,
                                                                 device_map="cuda").eval()

    def infer(self, request: VLMRequest) -> VLMResult:
        t0 = time.perf_counter()
        images = list(request.images)
        messages = [{"role": "user", "content": [{"type": "image"} for _ in images]
                     + [{"type": "text", "text": request.prompt}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=images, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=request.max_new_tokens, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        decision, reason = parse_decision(text)
        ms = (time.perf_counter() - t0) * 1000
        return VLMResult(decision, text, ms, reason, source="vlm", timings={"qwen": ms})

    def close(self) -> None:
        pass


class HailoVLMBackend:
    """Qwen2-VL-2B-Instruct HEF via hailo_platform.genai.VLM on the shared Hailo-10H VDevice (Stage II).

    on_demand (`[hailo] vlm_on_demand`): load the VLM at the first infer() and release it after `idle_unload_s`
    seconds without use; otherwise it is loaded in the constructor. This is the fallback for when the VLM
    (2+ GB) cannot stay resident next to the detector and CLIP HEFs (docs/STAGE2_PORT.md, step 3). There is
    no background thread: idleness is checked lazily at the start of infer() and by `maybe_unload()`, which a
    caller can invoke from any periodic tick to free the memory while nothing is being asked.
    """

    def __init__(self, hef: str, optimize_memory_on_device: bool = False, on_demand: bool = False,
                 idle_unload_s: float = 60.0, clock=time.monotonic, prompt_style: str = "json"):
        import threading

        self.hef = str(hef)
        self.optimize_memory_on_device = optimize_memory_on_device
        self.on_demand, self.idle_unload_s, self._clock = on_demand, idle_unload_s, clock
        self.parse = parse_yes_no if prompt_style == "yes_no" else parse_decision
        self._lock = threading.RLock()
        self._vlm = None
        self._frame_hw = (336, 336)
        self._last_used = 0.0
        if not on_demand:
            self._load()

    def _load(self) -> None:
        from hailo_platform.genai import VLM  # lazy: only installed on the Hailo host

        from .hailo import shared_vdevice

        self._vlm = VLM(shared_vdevice(), self.hef, optimize_memory_on_device=self.optimize_memory_on_device)
        h, w = self._vlm.input_frame_shape()[:2]  # (336, 336, 3) uint8 RGB for Qwen2-VL-2B; ask, don't hard-code
        self._frame_hw = (int(h), int(w))
        frame_type = self._vlm.input_frame_format_type()
        if str(getattr(frame_type, "name", frame_type)).lower() != "uint8":  # _frames() sends uint8
            raise ValueError(f"{self.hef} expects {frame_type} frames, not UINT8")
        self._last_used = self._clock()

    def _release(self) -> None:
        if self._vlm is not None:
            vlm, self._vlm = self._vlm, None
            vlm.release()

    def maybe_unload(self) -> bool:
        """on_demand only: release the VLM if it has been idle for `idle_unload_s`. Returns True if it did."""
        with self._lock:
            if self.on_demand and self._vlm is not None and self._clock() - self._last_used >= self.idle_unload_s:
                self._release()
                return True
            return False

    def _frames(self, images) -> list:
        import numpy as np
        from PIL import Image

        h, w = self._frame_hw
        return [np.array(im.convert("RGB").resize((w, h), Image.BICUBIC), dtype=np.uint8) for im in images]  # writable copy

    def infer(self, request: VLMRequest) -> VLMResult:
        t0 = time.perf_counter()
        with self._lock:
            self.maybe_unload()
            if self._vlm is None:
                self._load()
            frames = self._frames(request.images)
            # one {"type": "image"} per frame: HailoRT requires the counts to match
            prompt = [{"role": "user", "content": [{"type": "image"} for _ in frames]
                       + [{"type": "text", "text": request.prompt}]}]
            self._vlm.clear_context()  # context persists between calls; every verdict must be independent
            text = self._vlm.generate_all(prompt=prompt, frames=frames, max_generated_tokens=request.max_new_tokens,
                                          do_sample=False)  # greedy, like the MLX backend; HailoRT rejects temperature 0
            self._last_used = self._clock()
        text = text.split("<|im_end|>")[0].strip()  # the end-of-turn token can stay on the string
        decision, reason = self.parse(text)
        ms = (time.perf_counter() - t0) * 1000
        return VLMResult(decision, text, ms, reason, source="vlm", timings={"qwen": ms})

    def close(self) -> None:
        with self._lock:
            self._release()


class EitherBackend:
    """Alert if either judge says suspect: the trained probe (fast, runs first) or the VLM.

    Used because on the 75-clip evaluation the two caught different clips; the VLM is skipped
    when the probe already says suspect.
    """

    def __init__(self, probe: VLMBackend, vlm: VLMBackend):
        self.probe = probe
        self.vlm = vlm

    def infer(self, request: VLMRequest) -> VLMResult:
        t0 = time.perf_counter()
        p = self.probe.infer(request)
        if p.decision == "suspect":
            return VLMResult("suspect", f"probe: {p.raw_text}", (time.perf_counter() - t0) * 1000, p.reason, source="probe",
                             timings=dict(p.timings))
        v = self.vlm.infer(request)
        return VLMResult(v.decision, f"probe: {p.raw_text} | vlm: {v.raw_text}", (time.perf_counter() - t0) * 1000,
                         v.reason if v.decision != "normal" else f"{p.reason}; vlm normal", source="vlm",
                         timings={**p.timings, **v.timings})

    def close(self) -> None:
        self.probe.close()
        self.vlm.close()


def probe_crop(cfg: dict) -> str | None:
    """Crop the trained classifier expects (from classifier.json) when the judge uses it, else None."""
    if cfg.get("backend") not in ("probe", "either"):
        return None
    from .config import resolve
    from .probe import classifier_crop

    path = resolve(cfg.get("classifier", "models/classifier.json"))
    return classifier_crop(path) if path.exists() else None


def make_backend(cfg: dict) -> VLMBackend:
    kind = cfg.get("backend", "mlx")
    runtime = cfg.get("runtime", "mlx")  # where "either" / "probe" run their VLM and CLIP: "mlx" (Mac) | "hailo"
    if runtime not in ("mlx", "hailo"):
        raise ValueError(f"Unknown vlm.runtime {runtime!r} (expected 'mlx' or 'hailo')")
    if kind == "either":
        return EitherBackend(make_backend({**cfg, "backend": "probe"}),
                             make_backend({**cfg, "backend": "hailo" if runtime == "hailo" else "mlx"}))
    if kind == "fake":
        return FakeVLMBackend()
    if kind == "mlx":
        return MLXVLMBackend(cfg["model"])
    if kind == "torch":
        return TorchVLMBackend(cfg["torch_model"], cfg.get("input_size", 336), cfg.get("torch_revision"))
    if kind == "hailo":
        from . import hailo
        from .config import resolve

        h = hailo.settings()
        return HailoVLMBackend(str(resolve(cfg.get("hailo_hef", "models/hailo/Qwen2-VL-2B-Instruct.hef"))),
                               h["optimize_memory_on_device"], h["vlm_on_demand"], h["idle_unload_s"],
                               prompt_style=cfg.get("prompt_style", "json"))
    if kind == "probe":
        from .config import resolve
        from .probe import HailoCLIPEmbedder, ProbeBackend

        embedder = None
        if runtime == "hailo":
            embedder = HailoCLIPEmbedder(str(resolve(cfg.get("hailo_clip_hef",
                                                             "models/hailo/clip_vit_b_16_image_encoder.hef"))))
        return ProbeBackend(resolve(cfg.get("classifier", "models/classifier.json")), embedder)
    raise ValueError(f"Unknown judge backend {kind!r} (expected 'mlx', 'torch', 'hailo', 'probe', 'either' or 'fake')")
