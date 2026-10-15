#!/usr/bin/env python3
# Copyright (c) 2018-2025, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""
LM Demo HTTP Server — serves an interactive web UI for LLM and VLM inference.

Unified server for both LLM and VLM modes:
  - LLM mode (lm_type='llm'): serves index.html, text-only /api/chat
  - VLM mode (lm_type='vlm'): serves vlm_index.html, image-upload gallery,
    /api/upload_image, /api/gallery/*, /api/vlm_chat

Both modes use UnifiedInference from unified_inference.py.
Invoked via DemoServer(host, port, pipeline_config_path, lm_type='llm').run().
"""

import os
import re
import sys
import io
import json
import queue
import socket
import threading
import time as time_module
import uuid
from io import BytesIO
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
from socketserver import ThreadingMixIn

from .unified_inference import UnifiedInference

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """HTTPServer that handles each request in a separate thread."""
    daemon_threads = True
    allow_reuse_address = True


# ---------------------------------------------------------------------------
# Streaming adapter
# ---------------------------------------------------------------------------

_STREAM_TIMEOUT = 300  # seconds


class _TokenWriter(io.TextIOBase):
    """Captures per-token stdout writes from UnifiedInference.generate()."""

    def __init__(self, q: "queue.Queue"):
        self._q = q
        self._active = False

    def write(self, s: str) -> int:
        if not s:
            return 0
        if not self._active:
            if "Response:" in s:
                self._active = True
            return len(s)
        if "\n\n=" in s:
            self._active = False
            return len(s)
        self._q.put(s)
        return len(s)

    def flush(self):
        pass


def _stream_generate(engine: UnifiedInference, prompt: str, **kwargs):
    """Yield decoded token strings by capturing generate()'s stdout."""
    q: "queue.Queue" = queue.Queue()
    writer = _TokenWriter(q)
    exc_holder: list = []

    def _run():
        old_stdout = sys.stdout
        sys.stdout = writer
        try:
            engine.generate(prompt=prompt, **kwargs)
        except Exception as e:
            exc_holder.append(e)
        finally:
            sys.stdout = old_stdout
            q.put(None)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    while True:
        try:
            item = q.get(timeout=_STREAM_TIMEOUT)
        except queue.Empty:
            print("[WARN] generation timed out — forcing stop", flush=True)
            break
        if item is None:
            break
        yield item
    t.join(timeout=5)
    if exc_holder:
        raise exc_holder[0]


# ---------------------------------------------------------------------------
# Sampling presets
# ---------------------------------------------------------------------------

PRESETS = {
    "Math/Code": {
        "description": "Precise answers for math and code",
        "temperature": 0.1, "top_k": 1, "top_p": 0.95, "repetition_penalty": 1.0,
    },
    "Factual Q&A": {
        "description": "Accurate factual responses",
        "temperature": 0.3, "top_k": 10, "top_p": 0.9, "repetition_penalty": 1.0,
    },
    "General Chat": {
        "description": "Balanced conversational responses",
        "temperature": 0.6, "top_k": 40, "top_p": 0.95, "repetition_penalty": 1.1,
    },
    "Explanations": {
        "description": "Detailed educational content",
        "temperature": 0.5, "top_k": 30, "top_p": 0.9, "repetition_penalty": 1.15,
    },
    "Creative Writing": {
        "description": "Creative and diverse outputs",
        "temperature": 0.9, "top_k": 80, "top_p": 0.95, "repetition_penalty": 1.3,
    },
}

MIME_TYPES = {
    ".html": "text/html",
    ".css":  "text/css",
    ".js":   "application/javascript",
    ".json": "application/json",
    ".png":  "image/png",
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif":  "image/gif",
    ".svg":  "image/svg+xml",
    ".ico":  "image/x-icon",
}

ALLOWED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB
THUMBNAIL_SIZE = (200, 200)


# ---------------------------------------------------------------------------
# Image gallery manager (VLM mode)
# ---------------------------------------------------------------------------

class ImageGalleryManager:
    """Manages an on-disk image gallery with thumbnails."""

    def __init__(self, gallery_dir: Path):
        self.gallery_dir = Path(gallery_dir)
        self.thumb_dir = self.gallery_dir / "thumb"
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self._scan_existing()

    def _scan_existing(self):
        """Generate thumbnails for any images already on disk."""
        if not HAS_PIL:
            return
        for file_path in self.gallery_dir.iterdir():
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in ALLOWED_IMAGE_FORMATS:
                continue
            thumb_path = self.thumb_dir / f"thumb_{file_path.stem}.jpg"
            if not thumb_path.exists():
                try:
                    self._make_thumbnail(Image.open(file_path), thumb_path)
                except Exception:
                    pass

    @staticmethod
    def _to_rgb(img) -> "Image":
        if img.mode in ("RGBA", "P", "LA"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            if img.mode == "P":
                img = img.convert("RGBA")
            bg.paste(img, mask=img.split()[-1] if img.mode in ("RGBA", "LA") else None)
            return bg
        return img.convert("RGB") if img.mode != "RGB" else img

    def _make_thumbnail(self, img, thumb_path: Path):
        thumb = self._to_rgb(img).copy()
        thumb.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
        thumb.save(thumb_path, "JPEG", quality=80, optimize=True)

    def save_image(self, file_data: bytes, original_filename: str) -> dict:
        if not HAS_PIL:
            raise RuntimeError("PIL is required for image upload")
        ts = int(time_module.time())
        uid = uuid.uuid4().hex[:8]
        image_id = f"img_{ts}_{uid}"
        ext = Path(original_filename).suffix.lower()
        if ext not in ALLOWED_IMAGE_FORMATS:
            ext = ".jpg"
        image_filename = f"{image_id}{ext}"
        thumb_filename = f"thumb_{image_id}.jpg"
        image_path = self.gallery_dir / image_filename
        thumb_path = self.thumb_dir / thumb_filename
        try:
            img = Image.open(BytesIO(file_data))
            img = self._to_rgb(img)
            w, h = img.size
            img.save(image_path, "JPEG", quality=85, optimize=True)
            self._make_thumbnail(img, thumb_path)
            return {
                "status": "success",
                "image_id": image_id,
                "url": f"/api/gallery/{image_filename}",
                "thumbnail_url": f"/api/gallery/thumb/{thumb_filename}",
                "filename": original_filename,
                "size": image_path.stat().st_size,
                "dimensions": [w, h],
            }
        except Exception as e:
            image_path.unlink(missing_ok=True)
            thumb_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to process image: {e}")

    def list_images(self) -> list:
        images = []
        for fp in sorted(self.gallery_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not fp.is_file() or fp.suffix.lower() not in ALLOWED_IMAGE_FORMATS:
                continue
            image_id = fp.stem
            thumb = self.thumb_dir / f"thumb_{image_id}.jpg"
            images.append({
                "id": image_id,
                "url": f"/api/gallery/{fp.name}",
                "thumbnail_url": f"/api/gallery/thumb/{thumb.name}" if thumb.exists() else f"/api/gallery/{fp.name}",
                "filename": fp.name,
                "size": fp.stat().st_size,
            })
        return images

    def get_image_path(self, image_id: str) -> "Path | None":
        for fp in self.gallery_dir.iterdir():
            if fp.is_file() and fp.stem == image_id and fp.suffix.lower() in ALLOWED_IMAGE_FORMATS:
                return fp
        return None

    def get_file_path(self, filename: str, is_thumb: bool = False) -> "Path | None":
        base = self.thumb_dir if is_thumb else self.gallery_dir
        p = (base / filename).resolve()
        if p.is_relative_to(base.resolve()) and p.exists():
            return p
        return None

    def delete_image(self, image_id: str) -> bool:
        p = self.get_image_path(image_id)
        if p and p.exists():
            p.unlink()
            thumb = self.thumb_dir / f"thumb_{image_id}.jpg"
            thumb.unlink(missing_ok=True)
            return True
        return False


# ---------------------------------------------------------------------------
# Model manager
# ---------------------------------------------------------------------------

class ModelManager:
    """Thread-safe model holder. Model is pre-loaded from pipeline_config_path."""

    def __init__(self, pipeline_config_path: str, lm_type: str = "llm"):
        self.pipeline_config_path = pipeline_config_path
        self.lm_type = lm_type
        self.current_model: UnifiedInference = None
        self._lock = threading.Lock()
        self._busy = False
        self.last_tokens_per_sec = 0.0
        self.last_token_count = 0
        self.last_elapsed_time = 0.0
        self.last_prompt_tokens = 0

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    @is_busy.setter
    def is_busy(self, value: bool):
        with self._lock:
            self._busy = value

    def ensure_loaded(self):
        """Load the model at server start."""
        if self.current_model is None:
            print(f"Loading model from {self.pipeline_config_path} ...")
            self.current_model = UnifiedInference(self.pipeline_config_path)
            print(f"  Model loaded: {self.current_model.cfg.model.get('name', self.current_model.cfg.model_dir.name)}")

    def reload(self, pipeline_config_path: str):
        print(f"Loading model from {pipeline_config_path} ...")
        self.current_model = UnifiedInference(pipeline_config_path)
        self.pipeline_config_path = pipeline_config_path
        print(f"  Model loaded: {self.current_model.cfg.model.get('name', self.current_model.cfg.model_dir.name)}")


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class LMRequestHandler(BaseHTTPRequestHandler):

    model_manager: ModelManager = None
    gallery_manager: ImageGalleryManager = None  # set only in VLM mode

    def log_message(self, format, *args):
        print(f"[{self.address_string()}] {format % args}")

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def send_error_json(self, message, status=400):
        self.send_json({"error": message}, status)

    def serve_static_file(self, filepath: str):
        static_dir = Path(__file__).parent / "static"
        file_path = (static_dir / filepath).resolve()
        if not file_path.is_relative_to(static_dir.resolve()):
            self.send_error(403, "Forbidden")
            return
        if not file_path.exists():
            self.send_error(404, "File not found")
            return
        mime_type = MIME_TYPES.get(file_path.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", mime_type)
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        with open(file_path, "rb") as f:
            self.wfile.write(f.read())

    def serve_gallery_file(self, filename: str, is_thumb: bool = False):
        gm = self.gallery_manager
        if gm is None:
            self.send_error(404, "Gallery not available in LLM mode")
            return
        fp = gm.get_file_path(filename, is_thumb=is_thumb)
        if fp is None:
            self.send_error(404, "Image not found")
            return
        mime_type = MIME_TYPES.get(fp.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", mime_type)
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        with open(fp, "rb") as f:
            self.wfile.write(f.read())

    def do_GET(self):
        path = urlparse(self.path).path
        mm = self.model_manager

        if path == "/":
            # Route root to the appropriate UI based on mode
            if mm.lm_type == "vlm":
                self.serve_static_file("vlm_index.html")
            else:
                self.serve_static_file("index.html")
        elif path.startswith("/static/"):
            self.serve_static_file(path[8:])
        elif path == "/api/health":
            self.send_json({
                "status": "healthy",
                "lm_type": mm.lm_type,
                "model_loaded": mm.current_model is not None,
                "current_model": mm.pipeline_config_path,
                "is_busy": mm.is_busy,
                "last_tokens_per_sec": mm.last_tokens_per_sec,
                "last_token_count": mm.last_token_count,
                "last_elapsed_time": mm.last_elapsed_time,
                "last_prompt_tokens": mm.last_prompt_tokens,
            })
        elif path == "/api/models":
            model_name = (
                mm.current_model.cfg.model.get("name", mm.current_model.cfg.model_dir.name)
                if mm.current_model is not None else "Model"
            )
            self.send_json({"models": [{"name": model_name, "path": mm.pipeline_config_path}]})
        elif path == "/api/presets":
            presets = [
                {
                    "name": name,
                    "description": cfg["description"],
                    "parameters": {k: v for k, v in cfg.items() if k != "description"},
                }
                for name, cfg in PRESETS.items()
            ]
            self.send_json({"presets": presets})
        elif path == "/api/stats":
            self.send_json({
                "inference": {
                    "tokens_per_sec":  round(mm.last_tokens_per_sec, 2),
                    "token_count":     mm.last_token_count,
                    "elapsed_time":    round(mm.last_elapsed_time, 2),
                    "prompt_tokens":   mm.last_prompt_tokens,
                    "total_tokens":    mm.last_prompt_tokens + mm.last_token_count,
                }
            })
        # VLM gallery endpoints
        elif path.startswith("/api/gallery/thumb/"):
            self.serve_gallery_file(path[19:], is_thumb=True)
        elif path.startswith("/api/gallery/") and path != "/api/gallery":
            self.serve_gallery_file(path[13:])
        elif path == "/api/gallery":
            gm = self.gallery_manager
            if gm is None:
                self.send_json({"images": []})
            else:
                self.send_json({"images": gm.list_images()})
        else:
            self.send_error(404, "Not found")

    def do_DELETE(self):
        path = urlparse(self.path).path
        if path.startswith("/api/gallery/"):
            image_id = Path(path[13:]).stem
            if image_id.startswith("thumb_"):
                image_id = image_id[6:]
            gm = self.gallery_manager
            if gm and gm.delete_image(image_id):
                self.send_json({"status": "success"})
            else:
                self.send_error_json("Image not found", 404)
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/load_model":
            self._handle_load_model()
        elif path == "/api/chat":
            self._handle_chat()
        elif path == "/api/vlm_chat":
            self._handle_vlm_chat()
        elif path == "/api/upload_image":
            self._handle_upload_image()
        else:
            self.send_error(404, "Not found")

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _handle_load_model(self):
        try:
            data = self._read_json_body()
            config_path = data.get("config_path") or data.get("model_path")
            if not config_path:
                self.send_error_json("config_path is required")
                return
            self.model_manager.reload(config_path)
            self.send_json({"status": "success", "config_path": config_path})
        except json.JSONDecodeError:
            self.send_error_json("Invalid JSON")
        except Exception as e:
            import traceback; traceback.print_exc()
            self.send_error_json(str(e), 500)

    def _handle_chat(self):
        """LLM chat — accepts optional image_path for VLM passthrough."""
        if self.model_manager.is_busy:
            self.send_error_json("Server is busy — try again shortly.", 503)
            return
        self.model_manager.is_busy = True
        try:
            data = self._read_json_body()
            message    = data.get("message", "")
            image_path = data.get("image_path") or None
            max_tokens = int(data.get("max_tokens", 2048))
            temperature        = float(data.get("temperature", 0.6))
            top_k              = int(data.get("top_k", 50))
            top_p              = float(data.get("top_p", 0.95))
            repetition_penalty = float(data.get("repetition_penalty", 1.1))

            if not message:
                self.model_manager.is_busy = False
                self.send_error_json("message is required")
                return

            engine = self.model_manager.current_model
            if engine is None:
                self.model_manager.is_busy = False
                self.send_error_json("No model loaded", 503)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            t0 = time_module.time()
            token_count = 0
            try:
                prompt_tokens = len(engine.tokenizer.encode(message))
            except Exception:
                prompt_tokens = 0

            try:
                for token_text in _stream_generate(
                    engine, message,
                    image_path=image_path,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                ):
                    self.wfile.write(token_text.encode("utf-8"))
                    self.wfile.flush()
                    token_count += 1
            except BrokenPipeError:
                pass

            elapsed = time_module.time() - t0
            self.model_manager.last_token_count = token_count
            self.model_manager.last_elapsed_time = elapsed
            self.model_manager.last_prompt_tokens = prompt_tokens
            if elapsed > 0 and token_count > 0:
                self.model_manager.last_tokens_per_sec = token_count / elapsed

        except json.JSONDecodeError:
            self.send_error_json("Invalid JSON in request body")
        except Exception as e:
            import traceback; traceback.print_exc()
            try:
                self.send_error_json(str(e), 500)
            except Exception:
                pass
        finally:
            self.model_manager.is_busy = False

    def _handle_vlm_chat(self):
        """VLM chat — resolves image_ids from the gallery then calls UnifiedInference."""
        if self.model_manager.is_busy:
            self.send_error_json("Server is busy — try again shortly.", 503)
            return
        self.model_manager.is_busy = True
        try:
            data = self._read_json_body()
            message = data.get("message", "")
            # Accept image_ids list or legacy single image_id
            image_ids = data.get("image_ids", [])
            if not image_ids:
                single = data.get("image_id")
                if single:
                    image_ids = [single]
            max_tokens         = int(data.get("max_tokens", 512))
            temperature        = float(data.get("temperature", 0.6))
            top_k              = int(data.get("top_k", 50))
            top_p              = float(data.get("top_p", 0.95))
            repetition_penalty = float(data.get("repetition_penalty", 1.1))

            if not message:
                self.model_manager.is_busy = False
                self.send_error_json("message is required")
                return
            if not image_ids:
                self.model_manager.is_busy = False
                self.send_error_json("at least one image_id is required for VLM chat")
                return

            gm = self.gallery_manager
            if gm is None:
                self.model_manager.is_busy = False
                self.send_error_json("Gallery not initialised — set lm_type=vlm", 500)
                return

            # Resolve all image IDs to paths; only the first is used by UnifiedInference
            image_paths = []
            for img_id in image_ids:
                p = gm.get_image_path(img_id)
                if p is None:
                    self.model_manager.is_busy = False
                    self.send_error_json(f"Image '{img_id}' not found in gallery", 404)
                    return
                image_paths.append(str(p))

            if len(image_paths) > 1:
                print(f"[VLM] {len(image_paths)} images provided; using only the first.")
            image_path = image_paths[0]

            engine = self.model_manager.current_model
            if engine is None:
                self.model_manager.is_busy = False
                self.send_error_json("No model loaded", 503)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            t0 = time_module.time()
            token_count = 0
            try:
                for token_text in _stream_generate(
                    engine, message,
                    image_path=image_path,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                ):
                    self.wfile.write(token_text.encode("utf-8"))
                    self.wfile.flush()
                    token_count += 1
            except BrokenPipeError:
                pass

            elapsed = time_module.time() - t0
            self.model_manager.last_token_count = token_count
            self.model_manager.last_elapsed_time = elapsed
            if elapsed > 0 and token_count > 0:
                self.model_manager.last_tokens_per_sec = token_count / elapsed

        except json.JSONDecodeError:
            self.send_error_json("Invalid JSON")
        except Exception as e:
            import traceback; traceback.print_exc()
            try:
                self.send_error_json(str(e), 500)
            except Exception:
                pass
        finally:
            self.model_manager.is_busy = False

    def _handle_upload_image(self):
        """Handle multipart/form-data image upload into the gallery (VLM mode)."""
        gm = self.gallery_manager
        if gm is None:
            self.send_error_json("Image upload is only available in VLM mode", 400)
            return
        try:
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type:
                self.send_error_json("Content-Type must be multipart/form-data")
                return
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length > MAX_IMAGE_SIZE:
                self.send_error_json(f"Image too large (max {MAX_IMAGE_SIZE // 1024 // 1024} MB)")
                return
            body = self.rfile.read(content_length)
            boundary_match = re.search(r"boundary=(.+)", content_type)
            if not boundary_match:
                self.send_error_json("Invalid multipart boundary")
                return
            boundary = boundary_match.group(1).strip().strip('"')
            file_data, filename = self._parse_multipart(body, boundary)
            if file_data is None:
                self.send_error_json("No file found in request")
                return
            ext = Path(filename).suffix.lower()
            if ext not in ALLOWED_IMAGE_FORMATS:
                self.send_error_json(f"Invalid format. Allowed: {', '.join(ALLOWED_IMAGE_FORMATS)}")
                return
            result = gm.save_image(file_data, filename)
            self.send_json(result)
        except Exception as e:
            import traceback; traceback.print_exc()
            self.send_error_json(str(e), 500)

    @staticmethod
    def _parse_multipart(body: bytes, boundary: str):
        parts = body.split(f"--{boundary}".encode())
        for part in parts:
            if b"Content-Disposition" not in part:
                continue
            try:
                sep = part.index(b"\r\n\r\n")
                headers = part[:sep].decode("utf-8", errors="ignore")
                content = part[sep + 4:]
                if content.endswith(b"--\r\n"):
                    content = content[:-4]
                elif content.endswith(b"\r\n"):
                    content = content[:-2]
                if "filename=" in headers:
                    m = re.search(r'filename="([^"]+)"', headers)
                    if m:
                        return content, m.group(1)
            except (ValueError, UnicodeDecodeError):
                continue
        return None, None


# ---------------------------------------------------------------------------
# DemoServer — entry point used by the LMDemo pipeline
# ---------------------------------------------------------------------------

class DemoServer:
    """
    Wraps the HTTP server lifecycle for both LLM and VLM modes.

    LLM usage::

        DemoServer(host='0.0.0.0', port=8080,
                   pipeline_config_path='/path/to/model/pipeline_config.json',
                   lm_type='llm').run()

    VLM usage::

        DemoServer(host='0.0.0.0', port=8001,
                   pipeline_config_path='/path/to/vlm/pipeline_config.json',
                   lm_type='vlm').run()
    """

    def __init__(
        self,
        host: str,
        port: int,
        pipeline_config_path: str,
        lm_type: str = "llm",
    ):
        self.host = host
        self.port = port
        self.pipeline_config_path = pipeline_config_path
        self.lm_type = lm_type

    def run(self):
        model_manager = ModelManager(self.pipeline_config_path, lm_type=self.lm_type)
        model_manager.ensure_loaded()

        LMRequestHandler.model_manager = model_manager

        # Initialise gallery for VLM mode (stored alongside the model config)
        if self.lm_type == "vlm":
            gallery_dir = Path(self.pipeline_config_path).parent / "gallery"
            LMRequestHandler.gallery_manager = ImageGalleryManager(gallery_dir)
            print(f"  Gallery directory: {gallery_dir}")
        else:
            LMRequestHandler.gallery_manager = None

        httpd = ThreadingHTTPServer((self.host, self.port), LMRequestHandler)

        print("=" * 60)
        print(f"LM Demo Server  (lm_type={self.lm_type})")
        print("=" * 60)

        _net_ips = set()
        try:
            _s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            _s.settimeout(0.05)
            try:
                _s.connect(("10.255.255.255", 1))
                _net_ips.add(_s.getsockname()[0])
            except Exception:
                pass
            finally:
                _s.close()
        except Exception:
            pass
        try:
            for _info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                _ip = _info[4][0]
                if not _ip.startswith("127."):
                    _net_ips.add(_ip)
        except Exception:
            pass

        print(f"\n  Localhost  : http://localhost:{self.port}")
        for _ip in sorted(_net_ips):
            print(f"  Network    : http://{_ip}:{self.port}")
        if not _net_ips:
            print(f"  Network    : http://<this-machine-ip>:{self.port}")
        print()
        print(f"  SSH tunnel : ssh -L {self.port}:localhost:{self.port} <user>@<host>")
        print(f"\n  Press Ctrl+C to stop.")
        print("=" * 60 + "\n")

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down LM demo server...")
            httpd.shutdown()
