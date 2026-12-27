"""Inference engine, dataset discovery, caching, and metrics for the LLIE web app.

Reuses the repository's existing models, CLAHE post-processing, and metrics so
every visual output and number matches the notebooks and report exactly.
"""
from __future__ import annotations

import base64
import io
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import LOLv2Dataset
from src.metrics import calculate_fidelity, calculate_metrics
from src.models.direct_cnn import DirectCNN
from src.models.unet import UNet
from src.models.z_dce import ZeroDCE
from train import apply_clahe


MODEL_REGISTRY = OrderedDict([
    (
        "zero_dce_all",
        {
            "label": "Zero-DCE (All, E=0.6)",
            "subtitle": "Mô hình chính · không tham chiếu",
            "cls": ZeroDCE,
            "checkpoint": "zero_dce_all_seed_42.pth",
            "paradigm": "Zero-Reference",
        },
    ),
    (
        "zero_dce_all_046",
        {
            "label": "Zero-DCE (All, E=0.46)",
            "subtitle": "Không tham chiếu · biến thể E=0.46",
            "cls": ZeroDCE,
            "checkpoint": "zero_dce_all_0.46_mean_val_seed_42.pth",
            "paradigm": "Zero-Reference",
        },
    ),
    (
        "zero_dce_low",
        {
            "label": "Zero-DCE (Low-only)",
            "subtitle": "Không tham chiếu · chỉ ảnh Low",
            "cls": ZeroDCE,
            "checkpoint": "zero_dce_seed_42.pth",
            "paradigm": "Zero-Reference",
        },
    ),
    (
        "unet",
        {
            "label": "U-Net (base=16)",
            "subtitle": "Đối chứng · học có giám sát",
            "cls": UNet,
            "checkpoint": "unet_seed_42.pth",
            "paradigm": "Supervised",
        },
    ),
    (
        "d_cnn",
        {
            "label": "DirectCNN (7 lớp)",
            "subtitle": "Đối chứng · CNN phẳng cơ sở",
            "cls": DirectCNN,
            "checkpoint": "d_cnn_seed_42.pth",
            "paradigm": "Supervised",
        },
    ),
])


SPLIT_DEFS = OrderedDict([
    ("real_test", ("Real_captured / Test", REPO_ROOT / "dataset/LOL-v2/Real_captured/Test")),
    ("real_train", ("Real_captured / Train", REPO_ROOT / "dataset/LOL-v2/Real_captured/Train")),
])


def _scan_pairs(split_dir: Path) -> OrderedDict:
    low_dir = split_dir / "Low"
    normal_dir = split_dir / "Normal"
    if not low_dir.is_dir() or not normal_dir.is_dir():
        return OrderedDict()

    def build_map(directory: Path) -> Dict[str, Path]:
        mapping: Dict[str, Path] = {}
        for p in directory.iterdir():
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            m = re.search(r"\d+", p.stem)
            if m is None:
                continue
            mapping[m.group()] = p
        return mapping

    low_map = build_map(low_dir)
    normal_map = build_map(normal_dir)
    common_ids = sorted(set(low_map) & set(normal_map), key=int)

    pairs = OrderedDict()
    for key in common_ids:
        pairs[key] = {
            "id": key,
            "low_path": low_map[key],
            "normal_path": normal_map[key],
            "low_name": low_map[key].name,
            "normal_name": normal_map[key].name,
        }
    return pairs


def _tensor_to_png_data_url(chw: torch.Tensor) -> str:
    arr = (chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=3)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _make_resizer(max_side: Optional[int] = 600, multiple_of: int = 4) -> LOLv2Dataset:
    """Reuse LOLv2Dataset._resize_image without scanning dataset directories again."""
    helper = object.__new__(LOLv2Dataset)
    helper.max_side = max_side
    helper.multiple_of = multiple_of
    return helper


def _load_pil_rgb(path: Path, resizer: LOLv2Dataset) -> Tuple[Image.Image, Tuple[int, int]]:
    with Image.open(path) as img:
        im = ImageOps.exif_transpose(img).convert("RGB")
    orig_size = im.size  # (width, height)
    im = resizer._resize_image(im)
    return im, orig_size


def _pil_to_tensor(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _round_metrics(m: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for k, v in m.items():
        out[k] = None if v is None else round(float(v), 4)
    return out


class LLIEEngine:
    """Thread-safe inference engine with lazy model loading and raw-output LRU cache."""

    def __init__(
        self,
        device: Optional[str] = None,
        cache_limit: int = 32,
        max_side: int = 600,
        multiple_of: int = 4,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.ckpt_dir = REPO_ROOT / "output/checkpoints"
        self.cache_limit = cache_limit
        self.max_side = max_side
        self.multiple_of = multiple_of
        self._resizer = _make_resizer(max_side=max_side, multiple_of=multiple_of)

        self._lock = threading.Lock()
        self._models: Dict[str, torch.nn.Module] = {}
        self._model_meta: Dict[str, Dict] = {}
        self._raw_cache: OrderedDict[Tuple[str, str, str], torch.Tensor] = OrderedDict()
        self._metrics_cache: Dict[Tuple[str, str], Tuple[Dict, Dict]] = {}
        self._thumb_cache: OrderedDict[Tuple[str, str], bytes] = OrderedDict()

        # Discover only Real_captured splits
        self.splits: OrderedDict[str, Dict] = OrderedDict()
        for sid, (label, path) in SPLIT_DEFS.items():
            pairs = _scan_pairs(path)
            if pairs:
                self.splits[sid] = {"id": sid, "label": label, "pairs": pairs}

        # Pre-read checkpoint metadata without keeping every model on GPU
        for mid, info in MODEL_REGISTRY.items():
            ckpt_path = self.ckpt_dir / info["checkpoint"]
            if not ckpt_path.is_file():
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            n_params = sum(int(t.numel()) for t in state.values())
            best_val = ckpt.get("best_val_loss") if isinstance(ckpt, dict) else None
            self._model_meta[mid] = {
                "id": mid,
                "label": info["label"],
                "subtitle": info["subtitle"],
                "paradigm": info["paradigm"],
                "params": n_params,
                "best_val_loss": None if best_val is None else round(float(best_val), 6),
                "checkpoint": info["checkpoint"],
            }

    def get_meta(self) -> Dict:
        return {
            "device": str(self.device),
            "device_name": (
                torch.cuda.get_device_name(0)
                if self.device.type == "cuda" and torch.cuda.is_available()
                else "CPU"
            ),
            "max_side": self.max_side,
            "multiple_of": self.multiple_of,
            "default_model": "zero_dce_all" if "zero_dce_all" in self._model_meta else next(iter(self._model_meta)),
            "default_split": "real_test" if "real_test" in self.splits else next(iter(self.splits)),
            "models": list(self._model_meta.values()),
            "splits": [
                {"id": s["id"], "label": s["label"], "count": len(s["pairs"])}
                for s in self.splits.values()
            ],
        }

    def list_images(self, split_id: str) -> List[Dict]:
        split = self._require_split(split_id)
        return [
            {"id": p["id"], "low_name": p["low_name"], "normal_name": p["normal_name"]}
            for p in split["pairs"].values()
        ]

    def _require_split(self, split_id: str) -> Dict:
        if split_id not in self.splits:
            raise KeyError(f"Unknown split: {split_id}")
        return self.splits[split_id]

    def _require_pair(self, split_id: str, image_id: str) -> Dict:
        split = self._require_split(split_id)
        if image_id not in split["pairs"]:
            raise KeyError(f"Unknown image_id: {image_id}")
        return split["pairs"][image_id]

    def _get_model(self, model_id: str) -> torch.nn.Module:
        if model_id not in self._model_meta:
            raise KeyError(f"Unknown model_id: {model_id}")
        if model_id not in self._models:
            info = MODEL_REGISTRY[model_id]
            ckpt = torch.load(self.ckpt_dir / info["checkpoint"], map_location=self.device, weights_only=True)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model = info["cls"]().to(self.device)
            model.load_state_dict(state)
            model.eval()
            if hasattr(model, "return_curve"):
                model.return_curve = False
            self._models[model_id] = model
        return self._models[model_id]

    def get_image_path(self, split_id: str, image_id: str, kind: str) -> Path:
        pair = self._require_pair(split_id, image_id)
        if kind == "low":
            return pair["low_path"]
        if kind == "normal":
            return pair["normal_path"]
        raise ValueError("kind must be 'low' or 'normal'")

    def get_display_png_bytes(self, split_id: str, image_id: str, kind: str) -> bytes:
        path = self.get_image_path(split_id, image_id, kind)
        im, _ = _load_pil_rgb(path, self._resizer)
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=3)
        return buf.getvalue()

    def get_thumbnail_jpeg(self, split_id: str, image_id: str) -> bytes:
        pair = self._require_pair(split_id, image_id)
        key = (split_id, image_id)
        with self._lock:
            if key in self._thumb_cache:
                self._thumb_cache.move_to_end(key)
                return self._thumb_cache[key]
        with Image.open(pair["normal_path"]) as img:
            im = ImageOps.exif_transpose(img).convert("RGB")
        im.thumbnail((128, 96), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=78)
        raw = buf.getvalue()
        with self._lock:
            self._thumb_cache[key] = raw
            self._thumb_cache.move_to_end(key)
            while len(self._thumb_cache) > 250:
                self._thumb_cache.popitem(last=False)
        return raw

    def enhance(
        self,
        model_id: str,
        split_id: str,
        image_id: str,
        clahe: bool = False,
        clip_limit: float = 2.0,
        tile_size: int = 8,
    ) -> Dict:
        t0 = time.perf_counter()
        pair = self._require_pair(split_id, image_id)

        low_im, orig_low_size = _load_pil_rgb(pair["low_path"], self._resizer)
        normal_im, _ = _load_pil_rgb(pair["normal_path"], self._resizer)
        if normal_im.size != low_im.size:
            raise ValueError(
                f"Image size mismatch after resize: {pair['low_name']} ({low_im.size}) vs {pair['normal_name']} ({normal_im.size})"
            )
        low = _pil_to_tensor(low_im)
        normal = _pil_to_tensor(normal_im)

        cache_key = (model_id, split_id, image_id)
        cache_hit = False
        t_model_start = time.perf_counter()

        with self._lock:
            if cache_key in self._raw_cache:
                raw_out = self._raw_cache[cache_key]
                self._raw_cache.move_to_end(cache_key)
                cache_hit = True
            else:
                model = self._get_model(model_id)
                with torch.no_grad():
                    inp = low.unsqueeze(0).to(self.device)
                    out = model(inp).squeeze(0).detach().cpu().clamp(0, 1)
                raw_out = out
                self._raw_cache[cache_key] = raw_out
                self._raw_cache.move_to_end(cache_key)
                while len(self._raw_cache) > self.cache_limit:
                    self._raw_cache.popitem(last=False)

        model_ms = (time.perf_counter() - t_model_start) * 1000.0

        # Apply CLAHE on L* channel if enabled
        t_clahe_start = time.perf_counter()
        if clahe:
            final_out = apply_clahe(raw_out, clip_limit=clip_limit, tile_grid=(tile_size, tile_size))
        else:
            final_out = raw_out
        clahe_ms = (time.perf_counter() - t_clahe_start) * 1000.0 if clahe else 0.0

        # Reuse cached Input & GT metrics per (split, image_id)
        mkey = (split_id, image_id)
        with self._lock:
            cached_m = self._metrics_cache.get(mkey)
        if cached_m is None:
            m_input = _round_metrics({**calculate_metrics(low), **calculate_fidelity(low, normal)})
            m_gt = _round_metrics({**calculate_metrics(normal), "PSNR": None, "SSIM": None})
            with self._lock:
                self._metrics_cache[mkey] = (m_input, m_gt)
        else:
            m_input, m_gt = cached_m

        m_restored = _round_metrics({**calculate_metrics(final_out), **calculate_fidelity(final_out, normal)})
        total_ms = (time.perf_counter() - t0) * 1000.0

        h, w = int(final_out.shape[1]), int(final_out.shape[2])
        orig_w, orig_h = orig_low_size
        return {
            "model": self._model_meta[model_id],
            "split": split_id,
            "image": {
                "id": pair["id"],
                "low_name": pair["low_name"],
                "normal_name": pair["normal_name"],
                "width": w,
                "height": h,
                "orig_width": orig_w,
                "orig_height": orig_h,
                "resized": (orig_w, orig_h) != (w, h),
            },
            "clahe": {"enabled": bool(clahe), "clip_limit": float(clip_limit), "tile_size": int(tile_size)},
            "restored_png": _tensor_to_png_data_url(final_out),
            "metrics_restored": m_restored,
            "metrics_gt": m_gt,
            "metrics_input": m_input,
            "cache_hit": cache_hit,
            "timings_ms": {
                "model": round(model_ms, 1),
                "clahe": round(clahe_ms, 1),
                "total": round(total_ms, 1),
            },
        }
