"""CNN-Explainer-style layer, kernel, and pixel-level inspector for Zero-DCE.

Reuses LLIEEngine's model loader, LOLv2Dataset._resize_image, and train.apply_clahe
without modifying any core repository code or checkpoints.
"""
from __future__ import annotations

import base64
import io
import threading
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from app.inference import LLIEEngine, MODEL_REGISTRY, _load_pil_rgb, _pil_to_tensor
from src.models.z_dce import ZeroDCE
from train import apply_clahe


ZERO_DCE_MODELS = {
    mid for mid, info in MODEL_REGISTRY.items() if info["cls"] is ZeroDCE
}

# Ordered layer specifications matching src/models/z_dce.py verbatim
LAYER_SPECS: OrderedDict[str, Dict] = OrderedDict([
    ("e_conv1", {
        "name": "e_conv1",
        "label": "e_conv1",
        "activation": "ReLU",
        "in_channels": 3,
        "out_channels": 32,
        "main_src": "input",
        "skip_src": None,
        "skip_count": 0,
        "input_labels": ["R", "G", "B"],
    }),
    ("e_conv2", {
        "name": "e_conv2",
        "label": "e_conv2",
        "activation": "ReLU",
        "in_channels": 32,
        "out_channels": 32,
        "main_src": "e_conv1",
        "skip_src": None,
        "skip_count": 0,
    }),
    ("e_conv3", {
        "name": "e_conv3",
        "label": "e_conv3",
        "activation": "ReLU",
        "in_channels": 32,
        "out_channels": 32,
        "main_src": "e_conv2",
        "skip_src": None,
        "skip_count": 0,
    }),
    ("e_conv4", {
        "name": "e_conv4",
        "label": "e_conv4",
        "activation": "ReLU",
        "in_channels": 32,
        "out_channels": 32,
        "main_src": "e_conv3",
        "skip_src": None,
        "skip_count": 0,
    }),
    ("e_conv5", {
        "name": "e_conv5",
        "label": "e_conv5",
        "activation": "ReLU",
        "in_channels": 64,
        "out_channels": 32,
        "main_src": "e_conv4",
        "skip_src": "e_conv3",
        "skip_count": 32,  # torch.cat([x3, x4], dim=1)
    }),
    ("e_conv6", {
        "name": "e_conv6",
        "label": "e_conv6",
        "activation": "ReLU",
        "in_channels": 64,
        "out_channels": 32,
        "main_src": "e_conv5",
        "skip_src": "e_conv2",
        "skip_count": 32,  # torch.cat([x2, x5], dim=1)
    }),
    ("e_conv7", {
        "name": "e_conv7",
        "label": "e_conv7",
        "activation": "Tanh",
        "in_channels": 64,
        "out_channels": 24,
        "main_src": "e_conv6",
        "skip_src": "e_conv1",
        "skip_count": 32,  # torch.cat([x1, x6], dim=1)
    }),
])




def _resize_chw_array(arr: np.ndarray, max_side: int) -> np.ndarray:
    """Resize (H, W) or (H, W, 3) float array keeping aspect ratio."""
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return arr
    scale = max_side / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    if arr.ndim == 2:
        im = Image.fromarray(arr.astype(np.float32), mode="F").resize((nw, nh), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32)
    # RGB uint8-like or float
    chs = [
        np.asarray(
            Image.fromarray(arr[:, :, c].astype(np.float32), mode="F").resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        for c in range(arr.shape[2])
    ]
    return np.stack(chs, axis=-1)


def _png_data_url(uint8_arr: np.ndarray, compress_level: int = 3) -> str:
    buf = io.BytesIO()
    Image.fromarray(uint8_arr).save(buf, format="PNG", compress_level=compress_level)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _rgb_to_data_url(chw: np.ndarray, max_side: Optional[int] = None) -> str:
    hwc = np.clip(np.transpose(chw, (1, 2, 0)), 0.0, 1.0)
    if max_side is not None:
        hwc = np.clip(_resize_chw_array(hwc, max_side), 0.0, 1.0)
    return _png_data_url((hwc * 255.0).round().astype(np.uint8))


def _feature_to_gray_url(
    mat_hw: np.ndarray,
    mode: str = "nonneg",
    max_side: Optional[int] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> str:
    """Render a raw 2D feature map as authentic grayscale (no UI theme tinting).

    - mode='nonneg': 0 -> 0 (black), max -> 255 (white)
    - mode='signed': -bound -> 0 (black), 0 -> 128 (mid gray), +bound -> 255 (white)
    """
    m = _resize_chw_array(mat_hw, max_side) if max_side is not None else mat_hw
    if mode == "signed":
        bound = float(vmax) if vmax is not None else float(max(abs(m.min()), abs(m.max()), 1e-6))
        t = np.clip((m / max(bound, 1e-6) + 1.0) * 0.5, 0.0, 1.0)
    else:
        lo = float(m.min()) if vmin is None else float(vmin)
        hi = float(m.max()) if vmax is None else float(vmax)
        span = hi - lo
        t = np.zeros_like(m, dtype=np.float32) if span < 1e-7 else np.clip((m - lo) / span, 0.0, 1.0)
    gray = np.clip((t * 255.0).round(), 0, 255).astype(np.uint8)
    return _png_data_url(gray)


def _alpha_rgb_to_url(alpha_chw: np.ndarray, max_side: Optional[int] = None) -> str:
    """Visualize a 3-channel alpha map in [-1, 1] using brightness strength (darker = stronger lift)."""
    # Zero-DCE: negative alpha lifts dark regions; map [-1, 1] -> [0, 1] RGB preview
    hwc = np.transpose(alpha_chw, (1, 2, 0))
    if max_side is not None:
        hwc = _resize_chw_array(hwc, max_side)
    norm = np.clip((hwc + 1.0) * 0.5, 0.0, 1.0)
    return _png_data_url((norm * 255.0).round().astype(np.uint8))


def _stats(arr: np.ndarray) -> Dict[str, float]:
    return {
        "min": round(float(arr.min()), 4),
        "mean": round(float(arr.mean()), 4),
        "max": round(float(arr.max()), 4),
        "zero_pct": round(float((arr == 0).mean() * 100.0), 1),
        "energy": round(float(np.mean(np.abs(arr))), 5),
    }


def _describe_input_channel(layer_name: str, idx: int) -> Tuple[str, str]:
    """Return (label, branch) for an input channel index of a conv layer."""
    spec = LAYER_SPECS[layer_name]
    if layer_name == "e_conv1":
        return (["R", "G", "B"][idx], "input")
    if spec["skip_src"] is None:
        return (f"{spec['main_src']}[{idx}]", "main")
    sc = spec["skip_count"]
    if idx < sc:
        return (f"{spec['skip_src']}[{idx}]", "skip")
    return (f"{spec['main_src']}[{idx - sc}]", "main")


class ZeroDCEExplainer:
    """Captures and caches all Zero-DCE intermediate tensors (max 2 images in RAM)."""

    def __init__(self, engine: LLIEEngine, cache_limit: int = 2):
        self.engine = engine
        self.cache_limit = cache_limit
        self._lock = threading.Lock()
        # (model_id, split_id, image_id) -> dict of CPU numpy arrays + metadata
        self._cache: OrderedDict[Tuple[str, str, str], Dict] = OrderedDict()

    def _require_zdce_model(self, model_id: str) -> None:
        if model_id not in ZERO_DCE_MODELS:
            raise ValueError(
                f"Mô hình '{model_id}' không phải Zero-DCE. Vui lòng chọn một trong 3 mô hình Zero-DCE."
            )

    def _trace(self, model_id: str, split_id: str, image_id: str) -> Dict:
        self._require_zdce_model(model_id)
        key = (model_id, split_id, image_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        pair = self.engine._require_pair(split_id, image_id)
        low_im, orig_size = _load_pil_rgb(pair["low_path"], self.engine._resizer)
        low = _pil_to_tensor(low_im)  # (3, H, W) float32 [0, 1]

        with self.engine._lock:
            model = self.engine._get_model(model_id)
            if not isinstance(model, ZeroDCE):
                raise ValueError(f"Model {model_id} is not an instance of ZeroDCE")
            with torch.no_grad():
                x0 = low.unsqueeze(0).to(self.engine.device)
                z1 = model.e_conv1(x0)
                x1 = torch.relu(z1)
                z2 = model.e_conv2(x1)
                x2 = torch.relu(z2)
                z3 = model.e_conv3(x2)
                x3 = torch.relu(z3)
                z4 = model.e_conv4(x3)
                x4 = torch.relu(z4)
                cat34 = torch.cat([x3, x4], dim=1)
                z5 = model.e_conv5(cat34)
                x5 = torch.relu(z5)
                cat25 = torch.cat([x2, x5], dim=1)
                z6 = model.e_conv6(cat25)
                x6 = torch.relu(z6)
                cat16 = torch.cat([x1, x6], dim=1)
                z7 = model.e_conv7(cat16)
                x_r = torch.tanh(z7)

                alphas = torch.split(x_r, 3, dim=1)
                iters = [x0]
                enh = x0
                for alpha in alphas:
                    enh = enh + alpha * (torch.pow(enh, 2) - enh)
                    iters.append(enh)

                # Sanity check against direct forward
                ref = model(x0)
                max_diff = float((enh - ref).abs().max().item())

            weights = {}
            biases = {}
            for lname in LAYER_SPECS:
                conv = getattr(model, lname)
                weights[lname] = conv.weight.detach().cpu().numpy().astype(np.float32)
                biases[lname] = conv.bias.detach().cpu().numpy().astype(np.float32)

        def _cpu(t: torch.Tensor) -> np.ndarray:
            return t.squeeze(0).detach().cpu().numpy().astype(np.float32)

        entry = {
            "model_id": model_id,
            "model_meta": self.engine._model_meta[model_id],
            "split_id": split_id,
            "image_id": image_id,
            "low_name": pair["low_name"],
            "normal_name": pair["normal_name"],
            "height": int(low.shape[1]),
            "width": int(low.shape[2]),
            "orig_width": int(orig_size[0]),
            "orig_height": int(orig_size[1]),
            "input": _cpu(x0),
            "pre": {
                "e_conv1": _cpu(z1),
                "e_conv2": _cpu(z2),
                "e_conv3": _cpu(z3),
                "e_conv4": _cpu(z4),
                "e_conv5": _cpu(z5),
                "e_conv6": _cpu(z6),
                "e_conv7": _cpu(z7),
            },
            "post": {
                "e_conv1": _cpu(x1),
                "e_conv2": _cpu(x2),
                "e_conv3": _cpu(x3),
                "e_conv4": _cpu(x4),
                "e_conv5": _cpu(x5),
                "e_conv6": _cpu(x6),
                "e_conv7": _cpu(x_r),
            },
            "inputs_by_layer": {
                "e_conv1": _cpu(x0),
                "e_conv2": _cpu(x1),
                "e_conv3": _cpu(x2),
                "e_conv4": _cpu(x3),
                "e_conv5": _cpu(cat34),
                "e_conv6": _cpu(cat25),
                "e_conv7": _cpu(cat16),
            },
            "alphas": [_cpu(a) for a in alphas],
            "iters": [_cpu(it).clip(0.0, 1.0) for it in iters],  # I_0 .. I_8
            "weights": weights,
            "biases": biases,
            "verify_diff": max_diff,
        }

        with self._lock:
            self._cache[key] = entry
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_limit:
                self._cache.popitem(last=False)
        return entry

    def get_overview(
        self,
        model_id: str,
        split_id: str,
        image_id: str,
        clahe: bool = True,
        clip_limit: float = 2.0,
        tile_size: int = 8,
        thumb_max: int = 96,
    ) -> Dict:
        t0 = time.perf_counter()
        cache_hit = (model_id, split_id, image_id) in self._cache
        tr = self._trace(model_id, split_id, image_id)

        inp = tr["input"]
        input_channels = [
            {
                "index": c,
                "label": nm,
                "thumb": _feature_to_gray_url(inp[c], mode="nonneg", max_side=thumb_max, vmin=0.0, vmax=1.0),
                "stats": _stats(inp[c]),
            }
            for c, nm in enumerate(["R", "G", "B"])
        ]

        layers_out = []
        for lname, spec in LAYER_SPECS.items():
            post = tr["post"][lname]
            is_tanh = spec["activation"] == "Tanh"
            layer_max = float(max(abs(post.min()), abs(post.max()), 1e-6))
            channels = []
            for c in range(spec["out_channels"]):
                mat = post[c]
                st = _stats(mat)
                if lname == "e_conv7":
                    step_idx = c // 3 + 1
                    rgb_ch = ["R", "G", "B"][c % 3]
                    ch_label = f"α{step_idx}·{rgb_ch}"
                else:
                    ch_label = f"ch {c}"
                channels.append({
                    "index": c,
                    "label": ch_label,
                    "thumb": _feature_to_gray_url(
                        mat,
                        mode="signed" if is_tanh else "nonneg",
                        max_side=thumb_max,
                        vmin=None if is_tanh else 0.0,
                        vmax=layer_max,
                    ),
                    "stats": st,
                })

            # Top 8 channel indices ranked by activation energy (e_conv7 always keeps 0..23 order)
            if lname == "e_conv7":
                top_order = list(range(spec["out_channels"]))
            else:
                ranked = sorted(channels, key=lambda item: item["stats"]["energy"], reverse=True)
                top_order = [item["index"] for item in ranked]

            layers_out.append({
                "name": lname,
                "label": spec["label"],
                "activation": spec["activation"],
                "in_channels": spec["in_channels"],
                "out_channels": spec["out_channels"],
                "main_src": spec["main_src"],
                "skip_src": spec["skip_src"],
                "skip_count": spec["skip_count"],
                "stats": _stats(post),
                "top_order": top_order,
                "channels": channels,
            })

        # 8 alpha RGB parameter maps
        alpha_maps = [
            {
                "step": idx + 1,
                "label": f"α{idx + 1}",
                "thumb": _alpha_rgb_to_url(a, max_side=thumb_max),
                "stats": _stats(a),
            }
            for idx, a in enumerate(tr["alphas"])
        ]

        # Progression strip I_0 .. I_8
        le_steps = [
            {
                "step": idx,
                "label": "I₀ (Input)" if idx == 0 else f"I{idx}",
                "thumb": _rgb_to_data_url(im, max_side=140),
                "mean": round(float(im.mean()), 4),
                "min": round(float(im.min()), 4),
                "max": round(float(im.max()), 4),
            }
            for idx, im in enumerate(tr["iters"])
        ]

        # Optional final CLAHE stage
        final_stage = None
        if clahe:
            i8_t = torch.from_numpy(tr["iters"][8])
            c_t = apply_clahe(i8_t, clip_limit=clip_limit, tile_grid=(tile_size, tile_size)).numpy()
            final_stage = {
                "label": f"CLAHE ({clip_limit:.1f}, {tile_size}×{tile_size})",
                "thumb": _rgb_to_data_url(c_t, max_side=140),
                "mean": round(float(c_t.mean()), 4),
                "min": round(float(c_t.min()), 4),
                "max": round(float(c_t.max()), 4),
            }

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model": tr["model_meta"],
            "split": split_id,
            "image": {
                "id": tr["image_id"],
                "low_name": tr["low_name"],
                "normal_name": tr["normal_name"],
                "width": tr["width"],
                "height": tr["height"],
                "orig_width": tr["orig_width"],
                "orig_height": tr["orig_height"],
                "resized": (tr["orig_width"], tr["orig_height"]) != (tr["width"], tr["height"]),
            },
            "clahe": {"enabled": bool(clahe), "clip_limit": float(clip_limit), "tile_size": int(tile_size)},
            "input": {
                "label": "Input",
                "thumb": _rgb_to_data_url(inp, max_side=130),
                "channels": input_channels,
            },
            "layers": layers_out,
            "alpha_maps": alpha_maps,
            "le_steps": le_steps,
            "final_clahe": final_stage,
            "verify_diff": round(tr["verify_diff"], 10),
            "cache_hit": cache_hit,
            "elapsed_ms": round(elapsed_ms, 1),
        }

    def get_neuron_detail(
        self,
        model_id: str,
        split_id: str,
        image_id: str,
        layer_name: str,
        channel: int,
        top_k: int = 6,
    ) -> Dict:
        if layer_name == "le_curve":
            tr = self._trace(model_id, split_id, image_id)
            step = int(channel)
            if not (0 <= step <= 8):
                raise ValueError("LE-curve step must be in [0, 8]")
            alpha_idx = max(0, step - 1)
            return {
                "kind": "le_curve",
                "step": step,
                "width": tr["width"],
                "height": tr["height"],
                "i0_png": _rgb_to_data_url(tr["iters"][0], max_side=360),
                "i_prev_png": _rgb_to_data_url(tr["iters"][max(0, step - 1)], max_side=360),
                "i_curr_png": _rgb_to_data_url(tr["iters"][step], max_side=360),
                "alpha_png": _alpha_rgb_to_url(tr["alphas"][alpha_idx], max_side=360),
                "alpha_step": alpha_idx + 1,
                "alpha_stats": _stats(tr["alphas"][alpha_idx]),
                "curr_stats": _stats(tr["iters"][step]),
            }

        if layer_name not in LAYER_SPECS:
            raise ValueError(f"Unknown layer: {layer_name}")
        spec = LAYER_SPECS[layer_name]
        if not (0 <= channel < spec["out_channels"]):
            raise ValueError(f"channel out of range for {layer_name}: {channel}")

        tr = self._trace(model_id, split_id, image_id)
        inp_all = tr["inputs_by_layer"][layer_name]
        pre = tr["pre"][layer_name][channel]
        post = tr["post"][layer_name][channel]
        w_all = tr["weights"][layer_name][channel]  # (C_in, 3, 3)
        bias = float(tr["biases"][layer_name][channel])

        c_in = spec["in_channels"]
        is_tanh = spec["activation"] == "Tanh"

        # Rank contributing input channels by kernel weight L2 norm (all 3 RGB for e_conv1)
        if layer_name == "e_conv1":
            selected_idx = [0, 1, 2]
        else:
            norms = [(c, float(np.sqrt(np.sum(w_all[c] ** 2)))) for c in range(c_in)]
            norms.sort(key=lambda pair: pair[1], reverse=True)
            selected_idx = [c for c, _ in norms[:max(1, min(top_k, c_in))]]

        inputs_out = []
        for idx in selected_idx:
            lbl, branch = _describe_input_channel(layer_name, idx)
            inputs_out.append({
                "index": idx,
                "label": lbl,
                "branch": branch,
                "thumb": _feature_to_gray_url(inp_all[idx], mode="nonneg", max_side=200),
                "kernel": [[round(float(v), 5) for v in row] for row in w_all[idx]],
                "kernel_norm": round(float(np.sqrt(np.sum(w_all[idx] ** 2))), 5),
                "stats": _stats(inp_all[idx]),
            })

        ch_label = (
            f"α{channel // 3 + 1}·{['R', 'G', 'B'][channel % 3]}"
            if layer_name == "e_conv7"
            else f"ch {channel}"
        )
        return {
            "kind": "conv",
            "layer": layer_name,
            "channel": channel,
            "channel_label": ch_label,
            "activation": spec["activation"],
            "in_channels": c_in,
            "out_channels": spec["out_channels"],
            "skip_src": spec["skip_src"],
            "main_src": spec["main_src"],
            "bias": round(bias, 6),
            "width": tr["width"],
            "height": tr["height"],
            "pre_png": _feature_to_gray_url(pre, mode="signed", max_side=320),
            "post_png": _feature_to_gray_url(post, mode="signed" if is_tanh else "nonneg", max_side=320),
            "pre_stats": _stats(pre),
            "post_stats": _stats(post),
            "inputs": inputs_out,
        }

    def get_pixel_math(
        self,
        model_id: str,
        split_id: str,
        image_id: str,
        layer_name: str,
        channel: int,
        y: int,
        x: int,
        top_k: int = 6,
    ) -> Dict:
        tr = self._trace(model_id, split_id, image_id)
        h, w = tr["height"], tr["width"]
        y = max(0, min(h - 1, int(y)))
        x = max(0, min(w - 1, int(x)))

        if layer_name == "le_curve":
            rgb_names = ["R", "G", "B"]
            steps = []
            for n in range(1, 9):
                prev_rgb = tr["iters"][n - 1][:, y, x]
                alpha_rgb = tr["alphas"][n - 1][:, y, x]
                curr_rgb = tr["iters"][n][:, y, x]
                row = {"n": n}
                for ci, cname in enumerate(rgb_names):
                    p0 = float(prev_rgb[ci])
                    al = float(alpha_rgb[ci])
                    ct = p0 * p0 - p0
                    dl = al * ct
                    p1 = float(curr_rgb[ci])
                    row[cname] = {
                        "prev": round(p0, 5),
                        "alpha": round(al, 5),
                        "curve": round(ct, 5),
                        "delta": round(dl, 5),
                        "next": round(p1, 5),
                    }
                steps.append(row)
            return {
                "kind": "le_curve",
                "y": y,
                "x": x,
                "width": w,
                "height": h,
                "input_rgb": [round(float(tr["iters"][0][c, y, x]), 5) for c in range(3)],
                "output_rgb": [round(float(tr["iters"][8][c, y, x]), 5) for c in range(3)],
                "input_u8": [int(round(float(tr["iters"][0][c, y, x]) * 255.0)) for c in range(3)],
                "output_u8": [int(round(float(tr["iters"][8][c, y, x]) * 255.0)) for c in range(3)],
                "steps": steps,
            }

        if layer_name not in LAYER_SPECS:
            raise ValueError(f"Unknown layer: {layer_name}")
        spec = LAYER_SPECS[layer_name]
        if not (0 <= channel < spec["out_channels"]):
            raise ValueError(f"channel out of range: {channel}")

        inp_all = tr["inputs_by_layer"][layer_name]  # (C_in, H, W)
        w_all = tr["weights"][layer_name][channel]    # (C_in, 3, 3)
        bias = float(tr["biases"][layer_name][channel])
        c_in = spec["in_channels"]

        # Exact zero-padded 3x3 slice around (y, x) matching Conv2d(..., padding=1)
        padded = np.pad(inp_all, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
        patches = padded[:, y:y + 3, x:x + 3]  # (C_in, 3, 3)
        products = patches * w_all
        sums = products.sum(axis=(1, 2))  # (C_in,)
        total_conv_sum = float(sums.sum())
        pre_manual = total_conv_sum + bias
        post_manual = float(np.tanh(pre_manual)) if spec["activation"] == "Tanh" else max(0.0, pre_manual)

        pre_torch = float(tr["pre"][layer_name][channel, y, x])
        post_torch = float(tr["post"][layer_name][channel, y, x])

        if layer_name == "e_conv1":
            selected_idx = [0, 1, 2]
        else:
            norms = [(c, float(np.sqrt(np.sum(w_all[c] ** 2)))) for c in range(c_in)]
            norms.sort(key=lambda pair: pair[1], reverse=True)
            selected_idx = [c for c, _ in norms[:max(1, min(top_k, c_in))]]

        terms = []
        shown_sum = 0.0
        for idx in selected_idx:
            lbl, branch = _describe_input_channel(layer_name, idx)
            s_val = float(sums[idx])
            shown_sum += s_val
            terms.append({
                "index": idx,
                "label": lbl,
                "branch": branch,
                "patch": [[round(float(v), 4) for v in row] for row in patches[idx]],
                "kernel": [[round(float(v), 5) for v in row] for row in w_all[idx]],
                "product": [[round(float(v), 5) for v in row] for row in products[idx]],
                "partial_sum": round(s_val, 6),
            })

        return {
            "kind": "conv",
            "layer": layer_name,
            "channel": channel,
            "activation": spec["activation"],
            "y": y,
            "x": x,
            "width": w,
            "height": h,
            "is_border": (y == 0 or x == 0 or y == h - 1 or x == w - 1),
            "shown_channels": len(selected_idx),
            "total_channels": c_in,
            "terms": terms,
            "shown_sum": round(shown_sum, 6),
            "rest_sum": round(total_conv_sum - shown_sum, 6),
            "total_conv_sum": round(total_conv_sum, 6),
            "bias": round(bias, 6),
            "pre_act": round(pre_manual, 6),
            "post_act": round(post_manual, 6),
            "pre_torch": round(pre_torch, 6),
            "post_torch": round(post_torch, 6),
            "abs_error": float(abs(post_manual - post_torch)),
        }
