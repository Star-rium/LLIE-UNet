"""Localhost HTTP server for the LLIE model visualization web app.

Run with:
    /home/star_rium/projects/ml-env/bin/python app/server.py
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = (APP_DIR / "static").resolve()
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.inference import LLIEEngine
from app.explainer import DynamicModelExplainer

VALID_TILES = {2, 4, 8, 12, 16}


def make_handler(engine: LLIEEngine, explainer: DynamicModelExplainer):
    class LLIEHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Keep terminal log clean and compact
            sys.stderr.write(f"[app] {self.address_string()} {fmt % args}\n")

        def _send_json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, status, message):
            self._send_json({"error": message}, status=status)

        def _send_file(self, path: Path, cache_control: str = "no-cache"):
            mime, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path == "/api/meta":
                    return self._send_json(engine.get_meta())

                if path == "/api/images":
                    split_id = qs.get("split", ["real_test"])[0]
                    return self._send_json({"split": split_id, "images": engine.list_images(split_id)})

                if path == "/api/thumb":
                    split_id = qs.get("split", ["real_test"])[0]
                    image_id = qs.get("image_id", [""])[0]
                    raw = engine.get_thumbnail_jpeg(split_id, image_id)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if path == "/api/image":
                    split_id = qs.get("split", ["real_test"])[0]
                    image_id = qs.get("image_id", [""])[0]
                    kind = qs.get("kind", ["normal"])[0]
                    raw = engine.get_display_png_bytes(split_id, image_id, kind)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                # Static assets with strict traversal check
                rel = "index.html" if path == "/" else path.lstrip("/")
                if ".." in Path(rel).parts:
                    return self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid path")
                target = (STATIC_DIR / rel).resolve()
                try:
                    target.relative_to(STATIC_DIR)
                except ValueError:
                    return self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden")
                if not target.is_file():
                    return self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")
                return self._send_file(target)

            except KeyError as exc:
                return self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            except ValueError as exc:
                return self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                return self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

        def do_POST(self):
            parsed = urlparse(self.path)
            valid_post = {
                "/api/enhance",
                "/api/inspect/overview", "/api/inspect/neuron", "/api/inspect/pixel",
                "/api/zdce/overview", "/api/zdce/neuron", "/api/zdce/pixel",
            }
            if parsed.path not in valid_post:
                return self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 65536:
                    return self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid request body size")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))

                model_id = str(payload.get("model_id", "zero_dce_all"))
                split_id = str(payload.get("split", "real_test"))
                image_id = str(payload.get("image_id", ""))

                if parsed.path == "/api/enhance":
                    clahe = bool(payload.get("clahe", False))
                    clip_limit = float(payload.get("clip_limit", 2.0))
                    tile_size = int(payload.get("tile_size", 8))

                    if not (0.5 <= clip_limit <= 5.0):
                        return self._send_error_json(HTTPStatus.BAD_REQUEST, "clip_limit must be in [0.5, 5.0]")
                    if tile_size not in VALID_TILES:
                        return self._send_error_json(HTTPStatus.BAD_REQUEST, f"tile_size must be one of {sorted(VALID_TILES)}")

                    result = engine.enhance(
                        model_id=model_id,
                        split_id=split_id,
                        image_id=image_id,
                        clahe=clahe,
                        clip_limit=clip_limit,
                        tile_size=tile_size,
                    )
                    return self._send_json(result)

                if parsed.path in ("/api/inspect/overview", "/api/zdce/overview"):
                    clahe = bool(payload.get("clahe", True))
                    clip_limit = float(payload.get("clip_limit", 2.0))
                    tile_size = int(payload.get("tile_size", 8))
                    if not (0.5 <= clip_limit <= 5.0):
                        return self._send_error_json(HTTPStatus.BAD_REQUEST, "clip_limit must be in [0.5, 5.0]")
                    if tile_size not in VALID_TILES:
                        return self._send_error_json(HTTPStatus.BAD_REQUEST, f"tile_size must be one of {sorted(VALID_TILES)}")
                    result = explainer.get_overview(
                        model_id=model_id,
                        split_id=split_id,
                        image_id=image_id,
                        clahe=clahe,
                        clip_limit=clip_limit,
                        tile_size=tile_size,
                    )
                    return self._send_json(result)

                if parsed.path in ("/api/inspect/neuron", "/api/zdce/neuron"):
                    layer_name = str(payload.get("layer", "e_conv1"))
                    channel = int(payload.get("channel", 0))
                    top_k = int(payload.get("top_k", 6))
                    result = explainer.get_neuron_detail(
                        model_id=model_id,
                        split_id=split_id,
                        image_id=image_id,
                        layer_name=layer_name,
                        channel=channel,
                        top_k=max(1, min(12, top_k)),
                    )
                    return self._send_json(result)

                if parsed.path in ("/api/inspect/pixel", "/api/zdce/pixel"):
                    layer_name = str(payload.get("layer", "e_conv1"))
                    channel = int(payload.get("channel", 0))
                    y = int(payload.get("y", 0))
                    x = int(payload.get("x", 0))
                    top_k = int(payload.get("top_k", 6))
                    result = explainer.get_pixel_math(
                        model_id=model_id,
                        split_id=split_id,
                        image_id=image_id,
                        layer_name=layer_name,
                        channel=channel,
                        y=y,
                        x=x,
                        top_k=max(1, min(12, top_k)),
                    )
                    return self._send_json(result)

            except KeyError as exc:
                return self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            except (ValueError, json.JSONDecodeError) as exc:
                return self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                return self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    return LLIEHandler


def main():
    parser = argparse.ArgumentParser(description="LLIE Model Visualizer (localhost)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None, help="cuda or cpu (auto by default)")
    parser.add_argument("--max-side", type=int, default=600, help="Max image side before inference (matches LOLv2Dataset)")
    args = parser.parse_args()

    engine = LLIEEngine(device=args.device, max_side=args.max_side)
    explainer = DynamicModelExplainer(engine, cache_limit=2)
    meta = engine.get_meta()
    print(f"LLIE Visualizer starting on http://{args.host}:{args.port}")
    print(f"Device: {meta['device']} ({meta['device_name']}) | max_side={meta['max_side']}, multiple_of={meta['multiple_of']}")
    print(f"Models loaded metadata: {len(meta['models'])} | Splits: {[s['id'] + ':' + str(s['count']) for s in meta['splits']]}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, explainer))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
