from __future__ import annotations

import hashlib
import urllib.parse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from .server_http import gzip_response_body, if_none_match_contains


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_ASSET_VERSION_PLACEHOLDER = "__CODOXEAR_ASSET_VERSION__"
STATIC_ATTACH_MAX_BYTES_PLACEHOLDER = "__CODOXEAR_ATTACH_MAX_BYTES__"
FRONTEND_ASSET_FILES = (
    "dist/app.bundle.js",
    "app.css",
    "themes/paper.css",
    "themes/clay.css",
    "themes/slate.css",
)
SHELL_ASSET_FILES = (
    "favicon.svg",
    "favicon.png",
    "apple-touch-icon.png",
    "manifest.webmanifest",
    "service-worker.js",
)
UI_IMAGE_ASSET_FILES = (
    "codoxear-icon.svg",
    "codoxear-icon.png",
    "logos/codex.svg",
    "logos/pi.svg",
    "logos/cc.svg",
    "logos/oar.svg",
)
STATIC_ASSET_VERSION_FILES = FRONTEND_ASSET_FILES + SHELL_ASSET_FILES + UI_IMAGE_ASSET_FILES
MONACO_ASSET_ROOT = "monaco"
TOP_LEVEL_STATIC_ASSETS = (
    ("/favicon.ico", "favicon.png"),
    ("/manifest.webmanifest", "manifest.webmanifest"),
    ("/service-worker.js", "service-worker.js"),
    ("/katex.min.css", "vendor/katex.min.css"),
    ("/katex.min.js", "vendor/katex.min.js"),
    ("/pdf.mjs", "vendor/pdf.mjs"),
    ("/pdf.worker.mjs", "vendor/pdf.worker.mjs"),
    *((f"/{name}", name) for name in FRONTEND_ASSET_FILES),
    ("/favicon.png", "favicon.png"),
    ("/apple-touch-icon.png", "apple-touch-icon.png"),
    ("/", "index.html"),
)
CONTENT_SECURITY_POLICY = "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; worker-src 'self' blob:; font-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"


@dataclass(frozen=True)
class StaticRouteDeps:
    static_dir: Path
    top_level_static_assets: tuple[tuple[str, str], ...]
    read_static_bytes: Callable[[Path], bytes]
    static_cache_control_headers: Callable[..., dict[str, str]]
    content_security_policy: str


def static_cache_control_headers(*, versioned: bool, is_html: bool) -> dict[str, str]:
    if versioned and not is_html:
        return {"Cache-Control": "public, max-age=31536000, immutable"}
    return {"Cache-Control": "no-cache"}


def _static_version_asset_paths(base: Path) -> list[tuple[str, Path]]:
    assets: list[tuple[str, Path]] = []
    for rel in STATIC_ASSET_VERSION_FILES:
        assets.append((rel, base / rel))
    monaco_root = base / MONACO_ASSET_ROOT
    if monaco_root.is_dir():
        for path in sorted((p for p in monaco_root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(base).as_posix()):
            assets.append((path.relative_to(base).as_posix(), path))
    return assets


@lru_cache(maxsize=None)
def static_asset_version(static_dir: Path = STATIC_DIR) -> str:
    base = static_dir.resolve()
    digest = hashlib.sha256()
    for rel, raw_path in _static_version_asset_paths(base):
        path = raw_path.resolve()
        if not str(path).startswith(str(base)):
            raise ValueError(f"static asset escaped static dir: {path}")
        if not path.is_file():
            continue
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:12]


def read_static_bytes(path: Path, *, attach_upload_max_bytes: int) -> bytes:
    data = path.read_bytes()
    if path.suffix != ".html":
        return data
    replacements = {
        STATIC_ASSET_VERSION_PLACEHOLDER.encode("ascii"): static_asset_version(path.parent).encode("ascii"),
        STATIC_ATTACH_MAX_BYTES_PLACEHOLDER.encode("ascii"): str(attach_upload_max_bytes).encode("ascii"),
    }
    for placeholder, value in replacements.items():
        if placeholder in data:
            data = data.replace(placeholder, value)
    return data


def static_content_type(path: Path) -> str:
    if path.suffix == ".html":
        return "text/html; charset=utf-8"
    if path.suffix in (".js", ".mjs"):
        return "text/javascript; charset=utf-8"
    if path.suffix == ".css":
        return "text/css; charset=utf-8"
    if path.suffix == ".webmanifest":
        return "application/manifest+json; charset=utf-8"
    if path.suffix == ".png":
        return "image/png"
    if path.suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if path.suffix == ".webp":
        return "image/webp"
    if path.suffix == ".svg":
        return "image/svg+xml; charset=utf-8"
    if path.suffix == ".ico":
        return "image/x-icon"
    if path.suffix == ".json" or path.suffix == ".map":
        return "application/json; charset=utf-8"
    if path.suffix in (".woff", ".woff2"):
        return "font/woff2" if path.suffix == ".woff2" else "font/woff"
    if path.suffix == ".ttf":
        return "font/ttf"
    if path.suffix == ".wasm":
        return "application/wasm"
    return "application/octet-stream"


def handle_static_get_route(handler: Any, *, path: str, query: str, deps: StaticRouteDeps) -> bool:
    rel = static_route_asset(path, top_level_static_assets=deps.top_level_static_assets)
    if rel is None:
        return False
    send_static_file(handler, rel, query=query, deps=deps)
    return True


STATIC_SERVABLE_SUFFIXES = {".js", ".mjs", ".css", ".html", ".png", ".svg", ".json", ".webmanifest", ".map", ".ico", ".woff", ".woff2"}


def static_route_asset(path: str, *, top_level_static_assets: tuple[tuple[str, str], ...] = TOP_LEVEL_STATIC_ASSETS) -> str | None:
    for route, asset in top_level_static_assets:
        if path == route:
            return asset
    if path.startswith("/static/"):
        return path[len("/static/") :]
    if path.startswith("/monaco/"):
        return f"monaco/{path[len('/monaco/') :]}"
    # The API namespace is owned by its own route chain, which runs after this
    # handler and whose URLs legitimately end in a servable suffix (the raw
    # document preview route ends in the document's own ".html", and its
    # relative subresources end in ".png"/".css"/...). Claiming those paths
    # here would answer them with a static-file 404 before the API ever sees
    # them.
    if path == "/api" or path.startswith("/api/"):
        return None
    # Any real file present in the static dir with a servable extension is
    # served from the top level too, so a new frontend module can never fall
    # through to the SPA fallback (which broke boot when a file was added
    # without a whitelist entry).
    rel = path.lstrip("/")
    if rel and not rel.startswith(".") and Path(rel).suffix in STATIC_SERVABLE_SUFFIXES:
        return rel
    return None


def send_static_file(handler: Any, rel: str, *, query: str, deps: StaticRouteDeps) -> None:
    static_root = deps.static_dir.resolve()
    path = (static_root / rel.lstrip("/")).resolve()
    try:
        path.relative_to(static_root)
    except ValueError:
        handler.send_error(404)
        return
    if not path.exists() or not path.is_file():
        handler.send_error(404)
        return
    is_html = path.suffix == ".html"
    if is_html:
        # HTML is the only static response whose served bytes differ from the
        # file on disk: read_static_bytes injects the content-hashed asset
        # version and the attachment limit. A release that changes only assets
        # leaves index.html's stat untouched while the rendered ?v= URLs (the
        # representation) change, so a stat-based validator would answer 304
        # for a changed representation and pin clients to immutable old asset
        # URLs. The HTML validator therefore hashes the final substituted
        # bytes. It stays weak and is computed before any content coding, so
        # one validator is shared across gzip/identity encodings like the
        # non-HTML stat validators.
        data = deps.read_static_bytes(path)
        etag = f'W/"{hashlib.sha256(data).hexdigest()}"'
    else:
        data = None
        stat = path.stat()
        etag = f'W/"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
    cache_headers = deps.static_cache_control_headers(
        versioned="v" in urllib.parse.parse_qs(query, keep_blank_values=True),
        is_html=is_html,
    )
    if if_none_match_contains(handler.headers.get("If-None-Match"), etag):
        # Unversioned static URLs (for example Monaco's worker assets, whose
        # URLs the editor computes internally) are served no-cache. The ETag
        # turns their mandatory per-load revalidation into a cheap 304
        # instead of a full re-download.
        handler.send_response(304)
        handler.send_header("ETag", etag)
        handler.send_header("Content-Length", "0")
        for name, value in cache_headers.items():
            handler.send_header(name, value)
        handler.end_headers()
        return
    if data is None:
        data = deps.read_static_bytes(path)
    body, gzip_encoded = gzip_response_body(handler, data)
    handler.send_response(200)
    handler.send_header("Content-Type", static_content_type(path))
    if gzip_encoded:
        handler.send_header("Content-Encoding", "gzip")
        handler.send_header("Vary", "Accept-Encoding")
    if path.suffix == ".html":
        handler.send_header("Content-Security-Policy", deps.content_security_policy)
        handler.send_header("X-Frame-Options", "DENY")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("ETag", etag)
    for name, value in cache_headers.items():
        handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(body)
