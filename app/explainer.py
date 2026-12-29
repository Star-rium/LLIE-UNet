"""Dynamic PyTorch forward-hook explainer for ANY LLIE Conv2d architecture.

Automatically discovers executed Conv2d layers, activation functions,
torch.cat skip connections, kernel/stride/padding/dilation/groups parameters,
optional Zero-DCE LE-curve iterations (for any n_iters), and final model output
without hardcoding layer names, channel counts, or model types.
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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from app.inference import LLIEEngine, _load_pil_rgb, _pil_to_tensor, _round_metrics
from src.metrics import calculate_fidelity, calculate_metrics
from train import apply_clahe


def _resize_chw_array(arr: np.ndarray, max_side: int) -> np.ndarray:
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
    """Render raw 2D feature map as authentic 1-channel grayscale (mode='L')."""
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


def _apply_act_np(x: float, act: str) -> float:
    if act == "ReLU":
        return max(0.0, x)
    if act == "Tanh":
        return float(np.tanh(x))
    if act == "Sigmoid":
        return float(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))
    if act == "LeakyReLU":
        return x if x >= 0.0 else 0.01 * x
    if act == "SiLU":
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
        return float(x * s)
    return x


def _pair_to_tuple(val) -> Tuple[int, int]:
    if isinstance(val, int):
        return (val, val)
    return (int(val[0]), int(val[1]))


def _trace_module(model: nn.Module, x_chw: torch.Tensor, device: torch.device) -> Dict:
    """Dynamically trace any Conv2d-based LLIE model using forward hooks and op wrappers."""
    mod_names = {m: n for n, m in model.named_modules()}

    # Collected runtime execution records
    layer_records: List[Dict] = []
    rec_by_name: Dict[str, Dict] = {}
    tensor_origin: Dict[int, str] = {}            # id(tensor) -> layer_name or "input"
    ptr_origin: Dict[int, str] = {}               # data_ptr -> latest layer_name (for inplace)
    cat_sources: Dict[int, List[Tuple[str, int]]] = {}  # id(cat_out) -> [(origin_name, ch_count), ...]
    split_candidates: List[Tuple[str, torch.Tensor]] = []
    hooks = []

    def get_origin(t: torch.Tensor) -> str:
        tid = id(t)
        if tid in tensor_origin:
            return tensor_origin[tid]
        try:
            ptr = t.data_ptr()
            if ptr in ptr_origin:
                return ptr_origin[ptr]
        except Exception:
            pass
        return "unknown"

    def mark_origin(t: torch.Tensor, name: str) -> None:
        tensor_origin[id(t)] = name
        try:
            ptr_origin[t.data_ptr()] = name
        except Exception:
            pass

    def conv_hook(mod: nn.Conv2d, args, out: torch.Tensor):
        name = mod_names.get(mod, f"conv_{len(layer_records)}")
        inp = args[0]
        if isinstance(inp, (tuple, list)):
            inp = inp[0]

        # Resolve input sources from cat_sources or direct tensor origin
        sources: List[Dict] = []
        raw_cat = cat_sources.get(id(inp))
        if raw_cat:
            offset = 0
            for src_name, ch_cnt in raw_cat:
                sources.append({
                    "from": src_name,
                    "ch_start": offset,
                    "ch_end": offset + ch_cnt,
                    "count": ch_cnt,
                })
                offset += ch_cnt
        else:
            src_name = get_origin(inp)
            sources.append({
                "from": src_name,
                "ch_start": 0,
                "ch_end": int(inp.shape[1]),
                "count": int(inp.shape[1]),
            })

        pre_clone = out.detach().cpu().clone().squeeze(0).numpy().astype(np.float32)
        inp_cpu = inp.detach().cpu().squeeze(0).numpy().astype(np.float32)
        w_cpu = mod.weight.detach().cpu().numpy().astype(np.float32)
        b_cpu = (
            mod.bias.detach().cpu().numpy().astype(np.float32)
            if mod.bias is not None
            else np.zeros(mod.out_channels, dtype=np.float32)
        )

        # Avoid duplicate name if module reused
        unique_name = name
        dup_i = 1
        while unique_name in rec_by_name:
            unique_name = f"{name}#{dup_i}"
            dup_i += 1

        rec = {
            "name": unique_name,
            "order": len(layer_records),
            "in_channels": int(mod.in_channels),
            "out_channels": int(mod.out_channels),
            "kernel_size": _pair_to_tuple(mod.kernel_size),
            "stride": _pair_to_tuple(mod.stride),
            "padding": _pair_to_tuple(mod.padding),
            "dilation": _pair_to_tuple(mod.dilation),
            "groups": int(mod.groups),
            "padding_mode": str(mod.padding_mode),
            "has_bias": mod.bias is not None,
            "inp_shape": [int(v) for v in inp.shape],
            "out_shape": [int(v) for v in out.shape],
            "input_arr": inp_cpu,
            "weight": w_cpu,
            "bias": b_cpu,
            "pre": pre_clone,
            "post": pre_clone,   # updated if an activation follows
            "activation": "Linear",
            "sources": sources,
            "_out_id": id(out),
            "_out_ptr": out.data_ptr(),
        }
        layer_records.append(rec)
        rec_by_name[unique_name] = rec
        mark_origin(out, unique_name)

    def _record_act(act_name: str, inp_t: torch.Tensor, out_t: torch.Tensor):
        if not isinstance(inp_t, torch.Tensor) or not isinstance(out_t, torch.Tensor):
            return
        # Match against the latest conv whose output matches inp_t id or data_ptr
        target_rec = None
        oid, optr = id(inp_t), inp_t.data_ptr()
        for r in reversed(layer_records):
            if r["_out_id"] == oid or r["_out_ptr"] == optr:
                target_rec = r
                break
        if target_rec is not None:
            post_np = out_t.detach().cpu().clone().squeeze(0).numpy().astype(np.float32)
            target_rec["post"] = post_np
            target_rec["activation"] = act_name
            target_rec["_out_id"] = id(out_t)
            target_rec["_out_ptr"] = out_t.data_ptr()
            mark_origin(out_t, target_rec["name"])
        else:
            mark_origin(out_t, get_origin(inp_t))

    def _propagate(inp_t, out_t):
        if isinstance(inp_t, torch.Tensor) and isinstance(out_t, torch.Tensor):
            mark_origin(out_t, get_origin(inp_t))

    # Attach hooks to leaf Conv2d, activation modules, and structural ops
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.ReLU):
            hooks.append(mod.register_forward_hook(lambda m, a, o: _record_act("ReLU", a[0], o)))
        elif isinstance(mod, nn.LeakyReLU):
            hooks.append(mod.register_forward_hook(lambda m, a, o: _record_act("LeakyReLU", a[0], o)))
        elif isinstance(mod, nn.Tanh):
            hooks.append(mod.register_forward_hook(lambda m, a, o: _record_act("Tanh", a[0], o)))
        elif isinstance(mod, nn.Sigmoid):
            hooks.append(mod.register_forward_hook(lambda m, a, o: _record_act("Sigmoid", a[0], o)))
        elif isinstance(mod, nn.SiLU):
            hooks.append(mod.register_forward_hook(lambda m, a, o: _record_act("SiLU", a[0], o)))
        elif isinstance(mod, nn.GELU):
            hooks.append(mod.register_forward_hook(lambda m, a, o: _record_act("GELU", a[0], o)))
        elif isinstance(mod, (nn.MaxPool2d, nn.AvgPool2d, nn.Upsample, nn.UpsamplingBilinear2d)):
            hooks.append(mod.register_forward_hook(lambda m, a, o: _propagate(a[0], o)))

    # Save and wrap functional ops temporarily (always restored in finally)
    orig_cat = torch.cat
    orig_split = torch.split
    orig_t_relu = torch.relu
    orig_f_relu = F.relu
    orig_t_tanh = torch.tanh
    orig_t_sig = torch.sigmoid
    orig_f_interp = F.interpolate
    orig_f_pad = F.pad

    def w_cat(tensors, dim=0, *args, **kwargs):
        res = orig_cat(tensors, dim=dim, *args, **kwargs)
        if dim == 1 and isinstance(tensors, (list, tuple)) and tensors:
            srcs = []
            for t in tensors:
                if isinstance(t, torch.Tensor):
                    srcs.append((get_origin(t), int(t.shape[1])))
            cat_sources[id(res)] = srcs
        return res

    def w_split(tensor, split_size_or_sections, dim=0, *args, **kwargs):
        res = orig_split(tensor, split_size_or_sections, dim=dim, *args, **kwargs)
        if (
            dim == 1
            and split_size_or_sections == 3
            and isinstance(tensor, torch.Tensor)
            and tensor.ndim == 4
            and tensor.shape[1] >= 3
            and tensor.shape[1] % 3 == 0
        ):
            split_candidates.append((get_origin(tensor), tensor.detach().cpu().clone()))
        return res

    def w_t_relu(t, *a, **kw):
        o = orig_t_relu(t, *a, **kw)
        _record_act("ReLU", t, o)
        return o

    def w_f_relu(t, inplace=False):
        o = orig_f_relu(t, inplace=inplace)
        _record_act("ReLU", t, o)
        return o

    def w_t_tanh(t, *a, **kw):
        o = orig_t_tanh(t, *a, **kw)
        _record_act("Tanh", t, o)
        return o

    def w_t_sig(t, *a, **kw):
        o = orig_t_sig(t, *a, **kw)
        _record_act("Sigmoid", t, o)
        return o

    def w_f_interp(t, *a, **kw):
        o = orig_f_interp(t, *a, **kw)
        _propagate(t, o)
        return o

    def w_f_pad(t, *a, **kw):
        o = orig_f_pad(t, *a, **kw)
        _propagate(t, o)
        return o

    x0 = x_chw.unsqueeze(0).to(device)
    mark_origin(x0, "input")

    try:
        torch.cat = w_cat
        torch.split = w_split
        torch.relu = w_t_relu
        F.relu = w_f_relu
        torch.tanh = w_t_tanh
        torch.sigmoid = w_t_sig
        F.interpolate = w_f_interp
        F.pad = w_f_pad

        with torch.no_grad():
            final_out = model(x0)
    finally:
        torch.cat = orig_cat
        torch.split = orig_split
        torch.relu = orig_t_relu
        F.relu = orig_f_relu
        torch.tanh = orig_t_tanh
        torch.sigmoid = orig_t_sig
        F.interpolate = orig_f_interp
        F.pad = orig_f_pad
        for h in hooks:
            h.remove()

    output_np = final_out.squeeze(0).detach().cpu().clamp(0.0, 1.0).numpy().astype(np.float32)
    input_np = x_chw.detach().cpu().numpy().astype(np.float32)

    # Resolve main vs skip edges dynamically for every layer
    order_map = {r["name"]: r["order"] for r in layer_records}
    order_map["input"] = -1
    links: List[Dict] = []
    seen_edges = set()

    for r in layer_records:
        valid_srcs = [s for s in r["sources"] if s["from"] in order_map]
        if not valid_srcs:
            continue
        # Main branch = most recently executed upstream source
        max_ord = max(order_map[s["from"]] for s in valid_srcs)
        for s in valid_srcs:
            src = s["from"]
            if order_map[src] == max_ord and src != r["name"]:
                s["branch"] = "input" if src == "input" else "main"
            else:
                s["branch"] = "skip"
            edge_key = (src, r["name"], s["branch"])
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                lbl = f"cat {src} ({s['count']}ch)" if s["branch"] == "skip" else ""
                links.append({
                    "from": src,
                    "to": r["name"],
                    "kind": s["branch"],
                    "label": lbl,
                    "ch_count": s["count"],
                })

    # Detect dynamic LE-curve iteration chain (works for ANY n_iters!)
    alphas_np: List[np.ndarray] = []
    iters_np: List[np.ndarray] = []
    le_source_layer: Optional[str] = None
    verify_diff = 0.0

    for src_name, alpha_all in reversed(split_candidates):
        if alpha_all.shape[-2:] != x_chw.shape[-2:]:
            continue
        n_iters = alpha_all.shape[1] // 3
        a_list = [alpha_all.squeeze(0)[3 * i: 3 * (i + 1)].numpy().astype(np.float32) for i in range(n_iters)]
        cur = input_np.copy()
        seq = [cur]
        for a in a_list:
            cur = cur + a * (cur * cur - cur)
            seq.append(np.clip(cur, 0.0, 1.0))
        diff = float(np.abs(cur - final_out.squeeze(0).detach().cpu().numpy()).max())
        if diff < 1e-4:
            alphas_np = a_list
            iters_np = seq
            le_source_layer = src_name
            verify_diff = diff
            break

    # Clean up internal tensor refs
    for r in layer_records:
        r.pop("_out_id", None)
        r.pop("_out_ptr", None)

    return {
        "input": input_np,
        "output": output_np,
        "height": int(input_np.shape[1]),
        "width": int(input_np.shape[2]),
        "layers": layer_records,
        "layers_by_name": rec_by_name,
        "links": links,
        "alphas": alphas_np,
        "iters": iters_np,
        "le_source_layer": le_source_layer,
        "verify_diff": verify_diff,
    }


def _channel_source_info(rec: Dict, ch_idx: int) -> Tuple[str, str]:
    """Return (label, branch) for an input channel index using traced cat sources."""
    if rec["groups"] > 1:
        # Depthwise / grouped conv: map output-group local index to real input channel
        in_per_g = rec["in_channels"] // rec["groups"]
        if len(rec["sources"]) == 1 and rec["sources"][0]["from"] == "input" and rec["in_channels"] == 3:
            return (["R", "G", "B"][ch_idx], "input")
        for s in rec["sources"]:
            if s["ch_start"] <= ch_idx < s["ch_end"]:
                local = ch_idx - s["ch_start"]
                if s["from"] == "input" and s["count"] == 3:
                    return (["R", "G", "B"][local], "input")
                return (f"{s['from']}[{local}]", s.get("branch", "main"))
        return (f"ch[{ch_idx}]", "main")

    for s in rec["sources"]:
        if s["ch_start"] <= ch_idx < s["ch_end"]:
            local = ch_idx - s["ch_start"]
            if s["from"] == "input" and s["count"] == 3:
                return (["R", "G", "B"][local], "input")
            return (f"{s['from']}[{local}]", s.get("branch", "main"))
    if rec["in_channels"] == 3:
        return (["R", "G", "B"][ch_idx], "input")
    return (f"ch[{ch_idx}]", "main")


class DynamicModelExplainer:
    """Dynamic CNN-Explainer supporting Zero-DCE, U-Net, DirectCNN, and custom architectures."""

    def __init__(self, engine: LLIEEngine, cache_limit: int = 2):
        self.engine = engine
        self.cache_limit = cache_limit
        self._lock = threading.Lock()
        self._cache: OrderedDict[Tuple[str, str, str], Dict] = OrderedDict()

    def _trace(self, model_id: str, split_id: str, image_id: str) -> Dict:
        key = (model_id, split_id, image_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        pair = self.engine._require_pair(split_id, image_id)
        low_im, orig_size = _load_pil_rgb(pair["low_path"], self.engine._resizer)
        normal_im, _ = _load_pil_rgb(pair["normal_path"], self.engine._resizer)
        low = _pil_to_tensor(low_im)
        normal = _pil_to_tensor(normal_im)

        with self.engine._lock:
            model = self.engine._get_model(model_id)
            traced = _trace_module(model, low, self.engine.device)

        traced.update({
            "model_id": model_id,
            "model_meta": self.engine._model_meta[model_id],
            "split_id": split_id,
            "image_id": image_id,
            "low_name": pair["low_name"],
            "normal_name": pair["normal_name"],
            "orig_width": int(orig_size[0]),
            "orig_height": int(orig_size[1]),
            "normal_np": normal.numpy().astype(np.float32),
            "low_tensor": low,
            "normal_tensor": normal,
        })

        with self._lock:
            self._cache[key] = traced
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_limit:
                self._cache.popitem(last=False)
        return traced

    def _format_channel_label(self, tr: Dict, rec: Dict, ch: int) -> str:
        if tr["le_source_layer"] == rec["name"] and rec["out_channels"] % 3 == 0:
            step_idx = ch // 3 + 1
            rgb_ch = ["R", "G", "B"][ch % 3]
            return f"α{step_idx}·{rgb_ch}"
        return f"ch {ch}"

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
        for rec in tr["layers"]:
            post = rec["post"]
            is_signed = rec["activation"] in ("Tanh", "Linear", "LeakyReLU", "GELU")
            layer_max = float(max(abs(post.min()), abs(post.max()), 1e-6))
            channels = []
            for c in range(rec["out_channels"]):
                mat = post[c]
                st = _stats(mat)
                channels.append({
                    "index": c,
                    "label": self._format_channel_label(tr, rec, c),
                    "thumb": _feature_to_gray_url(
                        mat,
                        mode="signed" if is_signed else "nonneg",
                        max_side=thumb_max,
                        vmin=None if is_signed else 0.0,
                        vmax=layer_max,
                    ),
                    "stats": st,
                })

            if tr["le_source_layer"] == rec["name"] or rec["out_channels"] <= 8:
                top_order = list(range(rec["out_channels"]))
            else:
                ranked = sorted(channels, key=lambda item: item["stats"]["energy"], reverse=True)
                top_order = [item["index"] for item in ranked]

            skip_srcs = [s for s in rec["sources"] if s.get("branch") == "skip"]
            layers_out.append({
                "name": rec["name"],
                "label": rec["name"],
                "activation": rec["activation"],
                "in_channels": rec["in_channels"],
                "out_channels": rec["out_channels"],
                "kernel_size": list(rec["kernel_size"]),
                "stride": list(rec["stride"]),
                "padding": list(rec["padding"]),
                "dilation": list(rec["dilation"]),
                "groups": rec["groups"],
                "spatial_shape": rec["out_shape"][-2:],  # [H, W]
                "has_skip": bool(skip_srcs),
                "is_le_source": (tr["le_source_layer"] == rec["name"]),
                "stats": _stats(post),
                "top_order": top_order,
                "channels": channels,
            })

        # Optional LE-curve sequence (any n_iters!)
        alpha_maps = [
            {
                "step": idx + 1,
                "label": f"α{idx + 1}",
                "thumb": _alpha_rgb_to_url(a, max_side=thumb_max),
                "stats": _stats(a),
            }
            for idx, a in enumerate(tr["alphas"])
        ]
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

        # Final model output (right after last layer / LE-curve) + optional CLAHE + GT ref
        out_np = tr["output"]
        out_tensor = torch.from_numpy(out_np)
        m_raw = _round_metrics({
            **calculate_metrics(out_tensor),
            **calculate_fidelity(out_tensor, tr["normal_tensor"]),
        })

        final_stage = None
        m_clahe = None
        if clahe:
            c_t = apply_clahe(out_tensor, clip_limit=clip_limit, tile_grid=(tile_size, tile_size))
            c_np = c_t.numpy()
            final_stage = {
                "label": f"CLAHE ({clip_limit:.1f}, {tile_size}×{tile_size})",
                "thumb": _rgb_to_data_url(c_np, max_side=220),
                "mean": round(float(c_np.mean()), 4),
                "min": round(float(c_np.min()), 4),
                "max": round(float(c_np.max()), 4),
            }
            m_clahe = _round_metrics({
                **calculate_metrics(c_t),
                **calculate_fidelity(c_t, tr["normal_tensor"]),
            })

        last_layer_name = tr["layers"][-1]["name"] if tr["layers"] else "input"
        last_act = tr["layers"][-1]["activation"] if tr["layers"] else ""
        stage_label = (
            f"Sau LE-curve × {len(tr['alphas'])}"
            if tr["alphas"]
            else f"Sau {last_layer_name} ({last_act})"
        )

        # Build links including final link from last layer -> Output
        links = list(tr["links"])
        if tr["layers"]:
            links.append({
                "from": last_layer_name,
                "to": "output",
                "kind": "main",
                "label": f"LE ×{len(tr['alphas'])}" if tr["alphas"] else "",
                "ch_count": int(out_np.shape[0]),
            })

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
                "thumb": _rgb_to_data_url(inp, max_side=150),
                "channels": input_channels,
            },
            "layers": layers_out,
            "links": links,
            "output": {
                "label": "Output",
                "stage_label": stage_label,
                "shape": [1, int(out_np.shape[0]), int(out_np.shape[1]), int(out_np.shape[2])],
                "thumb": _rgb_to_data_url(out_np, max_side=280),
                "stats": _stats(out_np),
                "metrics": m_raw,
                "has_le_curve": bool(tr["alphas"]),
                "clahe_thumb": final_stage["thumb"] if final_stage else None,
                "clahe_label": final_stage["label"] if final_stage else None,
                "clahe_metrics": m_clahe,
                "gt_thumb": _rgb_to_data_url(tr["normal_np"], max_side=220),
            },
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
        tr = self._trace(model_id, split_id, image_id)

        if layer_name == "le_curve":
            n_iters = len(tr["alphas"])
            if n_iters == 0:
                raise ValueError("Mô hình này không có chuỗi LE-curve.")
            step = max(0, min(n_iters, int(channel)))
            alpha_idx = max(0, step - 1)
            return {
                "kind": "le_curve",
                "step": step,
                "n_iters": n_iters,
                "width": tr["width"],
                "height": tr["height"],
                "i0_png": _rgb_to_data_url(tr["iters"][0], max_side=360),
                "i_curr_png": _rgb_to_data_url(tr["iters"][step], max_side=360),
                "alpha_png": _alpha_rgb_to_url(tr["alphas"][alpha_idx], max_side=360),
                "alpha_step": alpha_idx + 1,
                "alpha_stats": _stats(tr["alphas"][alpha_idx]),
                "curr_stats": _stats(tr["iters"][step]),
            }

        if layer_name not in tr["layers_by_name"]:
            raise ValueError(f"Unknown layer: {layer_name}")
        rec = tr["layers_by_name"][layer_name]
        if not (0 <= channel < rec["out_channels"]):
            raise ValueError(f"channel out of range for {layer_name}: {channel}")

        inp_all = rec["input_arr"]
        pre = rec["pre"][channel]
        post = rec["post"][channel]
        w_out = rec["weight"][channel]  # (in_per_group, kh, kw)
        bias = float(rec["bias"][channel])

        groups = rec["groups"]
        in_per_g = rec["in_channels"] // groups
        out_per_g = rec["out_channels"] // groups
        g_idx = channel // out_per_g
        in_start = g_idx * in_per_g

        # Rank contributing input channels inside this channel's group by kernel L2 norm
        if in_per_g <= 3:
            selected_local = list(range(in_per_g))
        else:
            norms = [(lc, float(np.sqrt(np.sum(w_out[lc] ** 2)))) for lc in range(in_per_g)]
            norms.sort(key=lambda pair: pair[1], reverse=True)
            selected_local = [lc for lc, _ in norms[:max(1, min(top_k, in_per_g))]]

        is_signed = rec["activation"] in ("Tanh", "Linear", "LeakyReLU", "GELU")
        inputs_out = []
        for lc in selected_local:
            gc = in_start + lc
            lbl, branch = _channel_source_info(rec, gc)
            inputs_out.append({
                "index": gc,
                "local_index": lc,
                "label": lbl,
                "branch": branch,
                "thumb": _feature_to_gray_url(inp_all[gc], mode="nonneg", max_side=200),
                "kernel": [[round(float(v), 5) for v in row] for row in w_out[lc]],
                "kernel_norm": round(float(np.sqrt(np.sum(w_out[lc] ** 2))), 5),
                "stats": _stats(inp_all[gc]),
            })

        skip_srcs = [s["from"] for s in rec["sources"] if s.get("branch") == "skip"]
        main_srcs = [s["from"] for s in rec["sources"] if s.get("branch") != "skip"]
        return {
            "kind": "conv",
            "layer": layer_name,
            "channel": channel,
            "channel_label": self._format_channel_label(tr, rec, channel),
            "activation": rec["activation"],
            "in_channels": rec["in_channels"],
            "in_per_group": in_per_g,
            "out_channels": rec["out_channels"],
            "kernel_size": list(rec["kernel_size"]),
            "stride": list(rec["stride"]),
            "padding": list(rec["padding"]),
            "dilation": list(rec["dilation"]),
            "groups": groups,
            "skip_src": ", ".join(skip_srcs) if skip_srcs else None,
            "main_src": ", ".join(main_srcs) if main_srcs else None,
            "bias": round(bias, 6),
            "has_bias": rec["has_bias"],
            "width": int(pre.shape[1]),
            "height": int(pre.shape[0]),
            "inp_width": int(inp_all.shape[2]),
            "inp_height": int(inp_all.shape[1]),
            "pre_png": _feature_to_gray_url(pre, mode="signed", max_side=320),
            "post_png": _feature_to_gray_url(post, mode="signed" if is_signed else "nonneg", max_side=320),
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

        if layer_name == "le_curve":
            n_iters = len(tr["alphas"])
            if n_iters == 0:
                raise ValueError("Mô hình này không có chuỗi LE-curve.")
            h, w = tr["height"], tr["width"]
            y = max(0, min(h - 1, int(y)))
            x = max(0, min(w - 1, int(x)))
            rgb_names = ["R", "G", "B"]
            steps = []
            for n in range(1, n_iters + 1):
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
                "n_iters": n_iters,
                "y": y,
                "x": x,
                "width": w,
                "height": h,
                "input_rgb": [round(float(tr["iters"][0][c, y, x]), 5) for c in range(3)],
                "output_rgb": [round(float(tr["iters"][-1][c, y, x]), 5) for c in range(3)],
                "input_u8": [int(round(float(tr["iters"][0][c, y, x]) * 255.0)) for c in range(3)],
                "output_u8": [int(round(float(tr["iters"][-1][c, y, x]) * 255.0)) for c in range(3)],
                "steps": steps,
            }

        if layer_name not in tr["layers_by_name"]:
            raise ValueError(f"Unknown layer: {layer_name}")
        rec = tr["layers_by_name"][layer_name]
        if not (0 <= channel < rec["out_channels"]):
            raise ValueError(f"channel out of range: {channel}")

        pre_arr = rec["pre"]
        post_arr = rec["post"]
        oh, ow = int(pre_arr.shape[1]), int(pre_arr.shape[2])
        y = max(0, min(oh - 1, int(y)))
        x = max(0, min(ow - 1, int(x)))

        kh, kw = rec["kernel_size"]
        sh, sw = rec["stride"]
        ph, pw = rec["padding"]
        dh, dw = rec["dilation"]
        groups = rec["groups"]
        in_per_g = rec["in_channels"] // groups
        out_per_g = rec["out_channels"] // groups
        g_idx = channel // out_per_g
        in_start = g_idx * in_per_g

        # Exact padding matching PyTorch Conv2d(padding, padding_mode)
        inp_group = torch.from_numpy(rec["input_arr"][in_start: in_start + in_per_g]).unsqueeze(0)
        pad_mode = "constant" if rec["padding_mode"] == "zeros" else rec["padding_mode"]
        if ph > 0 or pw > 0:
            padded = F.pad(inp_group, (pw, pw, ph, ph), mode=pad_mode).squeeze(0).numpy()
        else:
            padded = inp_group.squeeze(0).numpy()

        row_idx = y * sh + np.arange(kh) * dh
        col_idx = x * sw + np.arange(kw) * dw
        patches = padded[:, row_idx[:, None], col_idx[None, :]]  # (in_per_g, kh, kw)

        w_out = rec["weight"][channel]  # (in_per_g, kh, kw)
        bias = float(rec["bias"][channel])
        products = patches * w_out
        sums = products.sum(axis=(1, 2))
        total_conv_sum = float(sums.sum())
        pre_manual = total_conv_sum + bias
        post_manual = _apply_act_np(pre_manual, rec["activation"])

        pre_torch = float(pre_arr[channel, y, x])
        post_torch = float(post_arr[channel, y, x])

        if in_per_g <= 3:
            selected_local = list(range(in_per_g))
        else:
            norms = [(lc, float(np.sqrt(np.sum(w_out[lc] ** 2)))) for lc in range(in_per_g)]
            norms.sort(key=lambda pair: pair[1], reverse=True)
            selected_local = [lc for lc, _ in norms[:max(1, min(top_k, in_per_g))]]

        terms = []
        shown_sum = 0.0
        ih, iw = int(rec["input_arr"].shape[1]), int(rec["input_arr"].shape[2])
        is_border = (
            (y * sh - ph < 0)
            or (x * sw - pw < 0)
            or (y * sh - ph + (kh - 1) * dh >= ih)
            or (x * sw - pw + (kw - 1) * dw >= iw)
        )
        for lc in selected_local:
            gc = in_start + lc
            lbl, branch = _channel_source_info(rec, gc)
            s_val = float(sums[lc])
            shown_sum += s_val
            terms.append({
                "index": gc,
                "label": lbl,
                "branch": branch,
                "patch": [[round(float(v), 4) for v in row] for row in patches[lc]],
                "kernel": [[round(float(v), 5) for v in row] for row in w_out[lc]],
                "product": [[round(float(v), 5) for v in row] for row in products[lc]],
                "partial_sum": round(s_val, 6),
            })

        return {
            "kind": "conv",
            "layer": layer_name,
            "channel": channel,
            "activation": rec["activation"],
            "kernel_size": [kh, kw],
            "groups": groups,
            "y": y,
            "x": x,
            "width": ow,
            "height": oh,
            "is_border": is_border,
            "shown_channels": len(selected_local),
            "total_channels": in_per_g,
            "total_layer_in_channels": rec["in_channels"],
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
            "pre_error": float(abs(pre_manual - pre_torch)),
        }


# Backwards-compatible alias
ZeroDCEExplainer = DynamicModelExplainer
