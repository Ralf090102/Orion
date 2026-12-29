"""
Orion Backend API - FastAPI Application

Main FastAPI application with CORS, lifespan events, and route registration.
"""

import errno
import logging
import os
import re
import socket
import sys
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send
from uvicorn.supervisors import ChangeReload

from backend.dependencies import cleanup_resources, initialize_resources, warm_up_retriever_background
from backend.metrics import metrics_collector
from src.utilities.config import VERSION

# On Windows, stdout/stderr only get UTF-8 automatically when attached to a
# real console. When this process is piped instead -- e.g. Tauri's sidecar
# spawn, or `python -m backend.app > log.txt` -- Python falls back to the
# system's legacy codepage (often cp1252), which can't encode the emoji/
# checkmarks used in log messages below and throughout backend/dependencies.py.
# That crashed startup and request logging (e.g. on /api/ingest) with
# `UnicodeEncodeError: 'charmap' codec can't encode character ...`. Force
# UTF-8 here so logging behaves the same regardless of how the process is
# launched, rather than relying on the caller to set PYTHONIOENCODING.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Configure logging (console + persistent rotating file under
# ${ORION_DATA_DIR}/logs/, request-id-tagged). Was logging.basicConfig()
# with a bare stderr handler and no file persistence -- release builds of
# the Tauri shell wrote no log files at all, which measurably slowed down
# diagnosing a live RAG-groundedness bug 2026-09-11. See Eru's
# Orion-Roadmap.md for the full decision record and backend/logging_setup.py
# for what this now configures.
from backend.logging_setup import configure_logging

configure_logging()
logger = logging.getLogger(__name__)


# ========== LIFESPAN EVENTS ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan events.

    Startup:
        - Initialize configuration
        - Load session manager
        - Warm up retriever and generator (optional)
        - Check Ollama connection

    Shutdown:
        - Cleanup resources
        - Close database connections
    """
    logger.info("🚀 Starting Orion Backend API...")

    try:
        # Initialize shared resources
        initialize_resources()
        logger.info("✅ Resources initialized successfully")

        # Start loading the embedding/reranker/vector-store models on a
        # background thread now, rather than waiting for the first real RAG
        # query to pay that cost cold. Non-blocking: the app finishes
        # starting up (and /health responds) immediately either way. See
        # warm_up_retriever_background()'s docstring for why this is safe to
        # race against a real query.
        warm_up_retriever_background()

    except Exception as e:
        logger.error(f"❌ Failed to initialize resources: {e}")
        raise

    # Application is running
    yield

    # Shutdown: cleanup resources
    logger.info("🛑 Shutting down Orion Backend API...")
    cleanup_resources()
    logger.info("✅ Cleanup complete")


# ========== FASTAPI APP ==========
app = FastAPI(
    title="Orion RAG Assistant API",
    description="Backend API for Orion - Local RAG Assistant with chat capabilities",
    version=VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ========== CORS MIDDLEWARE ==========
# Orion's frontend only ever runs as one of two origins -- the Vite dev
# server (`npm run dev`, per frontend/vite.config.ts) or the Tauri webview
# in production. A wildcard would let any website open in the user's
# regular browser make requests to a backend that talks to their local
# Ollama instance and knowledge base, so we allowlist explicitly instead.
#
# The production origin is matched by regex rather than one hardcoded
# string: Tauri v2 serves the app from the `tauri.localhost` host, but the
# exact scheme (http/https) is platform- and version-specific and wasn't
# empirically verified against a packaged build in this change. Neither
# `tauri.localhost` nor the `tauri://` scheme can be registered by a real
# website, so matching the pattern is as safe as listing every variant.
ALLOWED_ORIGINS = [
    "http://localhost:5173",  # Vite dev server (frontend/vite.config.ts devUrl)
    "http://127.0.0.1:5173",
]
ALLOWED_ORIGIN_REGEX = r"^(https?://tauri\.localhost|tauri://localhost)$"

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=False,  # nothing in this app uses cookies/credentialed requests
    allow_methods=["*"],  # Allow all HTTP methods
    allow_headers=["*"],  # Allow all headers
    expose_headers=["X-Total-Count", "X-Page-Size"],  # Custom headers for pagination
)


# ========== OTHER WEBSITES ==========
class RefuseOtherWebsites:
    """Keeps every website that is open in the user's browser away from this API, which has no login.

    CORS above only hides the answer from such a page; the request itself still arrives and would
    change settings or delete chats. Programs such as Lyra send no Origin and pass. The Host is
    checked because a website can point its own name at 127.0.0.1, and then counts as same-site.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        refusal = self._refusal(scope) if scope["type"] in ("http", "websocket") else None
        await (refusal or self.app)(scope, receive, send)

    @staticmethod
    def _refusal(scope: Scope) -> JSONResponse | None:
        headers = Headers(scope=scope)
        host = headers.get("host", "").rsplit(":", 1)[0].lower()
        if host not in ("localhost", "127.0.0.1", os.environ.get("ORION_HOST", "127.0.0.1")):
            return JSONResponse({"detail": "Orion answers to localhost and 127.0.0.1 only."}, status_code=400)

        reads_only = scope["type"] == "http" and scope["method"] in ("GET", "HEAD", "OPTIONS")
        origin = headers.get("origin")
        if reads_only or origin is None or origin in ALLOWED_ORIGINS or re.match(ALLOWED_ORIGIN_REGEX, origin):
            return None
        return JSONResponse({"detail": "Only Orion's own page can do this."}, status_code=403)


app.add_middleware(RefuseOtherWebsites)


# ========== METRICS MIDDLEWARE ==========
@app.middleware("http")
async def track_request_metrics(request: Request, call_next):
    """Records request count/latency/errors per route, keyed by route template
    (e.g. "GET /api/chat/{session_id}") rather than the raw resolved path, so
    metrics aggregate across different session/file IDs instead of fragmenting."""
    start = time.monotonic()
    response = await call_next(request)
    latency_ms = (time.monotonic() - start) * 1000

    route = request.scope.get("route")
    path = route.path if route is not None else request.url.path
    endpoint = f"{request.method} {path}"

    metrics_collector.record(endpoint=endpoint, latency_ms=latency_ms, is_error=response.status_code >= 500)
    return response


# ========== EXCEPTION HANDLERS ==========
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for uncaught errors."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": str(exc),
            "type": type(exc).__name__,
        },
    )


# ========== ROOT ENDPOINT ==========
@app.get("/", tags=["Root"])
async def root():
    """
    Root endpoint - API information.
    """
    return {
        "name": "Orion RAG Assistant API",
        "version": VERSION,
        "status": "running",
        "docs": "/docs",
        "redoc": "/redoc",
        "endpoints": {
            "health": "/health",
            "status": "/api/status",
            "config": "/api/config",
            "rag": "/api/ask, /api/query",
            "chat": "/api/chat/*",
            "ingestion": "/api/ingest/*",
            "speech": "/api/speech/*",
        },
    }


# ========== ROUTE REGISTRATION ==========
# Import and include routers
from backend.api import chat, documents, health, ingestion, models, rag, settings, speech

app.include_router(settings.router)
app.include_router(ingestion.router)
app.include_router(documents.router)
app.include_router(rag.router)
app.include_router(chat.router)
app.include_router(speech.router)
app.include_router(models.router)
app.include_router(health.router)


# ========== WEBSOCKET ROUTES ==========
from fastapi import WebSocket

from backend.dependencies import (
    get_config_dependency,
    get_generator_dependency,
    get_session_manager_dependency,
)
from backend.websockets.chat import chat_websocket_endpoint


@app.websocket("/ws/chat/{session_id}")
async def websocket_chat(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for real-time chat.

    Compatible with HuggingFace chat-ui and standard WebSocket clients.

    Args:
        websocket: WebSocket connection
        session_id: Chat session identifier

    Example usage (JavaScript):
        const ws = new WebSocket('ws://localhost:8000/ws/chat/abc123');

        ws.onopen = () => {
            ws.send(JSON.stringify({
                type: 'message',
                content: 'What is machine learning?',
                data: { rag_mode: 'auto', include_sources: true }
            }));
        };

        ws.onmessage = (event) => {
            const msg = JSON.parse(event.data);
            if (msg.type === 'token') {
                console.log(msg.content);
            }
        };
    """
    # Get dependencies manually (WebSocket doesn't support Depends)
    session_manager = get_session_manager_dependency()
    generator = get_generator_dependency(get_config_dependency())
    config = get_config_dependency()

    await chat_websocket_endpoint(
        websocket=websocket,
        session_id=session_id,
        session_manager=session_manager,
        generator=generator,
        config=config,
    )


# ========== START ==========
PORT_TAKEN = 98  # exit code, read by frontend/src-tauri/src/backend.rs. Uvicorn itself uses 1 and 3.


def _open_port(host: str, port: int) -> socket.socket:
    """Open the port for this process alone, or raise OSError if another program has it."""

    def opened(family: socket.AddressFamily, address: str, option: int) -> socket.socket:
        listener = socket.socket(family)
        try:
            listener.setsockopt(socket.SOL_SOCKET, option, 1)
            if family == socket.AF_INET6:
                listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            listener.bind((address, port))
        except OSError:
            listener.close()
            raise
        return listener

    if sys.platform != "win32":
        return opened(socket.AF_INET, host, socket.SO_REUSEADDR)

    # Windows opens 127.0.0.1 even while another program listens on every address, exclusive or
    # not. Only opening every address, of IPv6 too, finds that program, so that is tried first.
    if socket.has_dualstack_ipv6():
        opened(socket.AF_INET6, "::", socket.SO_EXCLUSIVEADDRUSE).close()
    opened(socket.AF_INET, "0.0.0.0", socket.SO_EXCLUSIVEADDRUSE).close()
    return opened(socket.AF_INET, host, socket.SO_EXCLUSIVEADDRUSE)


def main() -> None:
    """Run the API: `python -m backend.app`. ORION_HOST and ORION_PORT are for tests."""
    host = os.environ.get("ORION_HOST", "127.0.0.1")
    port = int(os.environ.get("ORION_PORT", "8000"))
    try:
        listener = _open_port(host, port)
    except OSError as e:
        # EACCES: the other program belongs to another user, or Windows itself keeps the port.
        if e.errno not in (errno.EADDRINUSE, errno.EACCES):
            raise
        print(f"Port {port} is used by another program. Close it and start Orion again.", file=sys.stderr)
        sys.exit(PORT_TAKEN)
    listener.set_inheritable(True)
    # backend.rs waits for "Port ... is Orion's": from here on, whoever answers there is this API.
    print(f"Port {port} is Orion's: http://{host}:{port}", flush=True)

    # backend.rs sets ORION_PACKAGED=1 when launching the bundled Python
    # runtime from a packaged/installed build, and 0 (or unset, for anyone
    # running `python -m backend.app` directly) in dev. Uvicorn's reload=True
    # spawns an extra file-watcher supervisor process that's pure overhead in
    # a shipped install -- nobody edits backend/src on an end user's machine
    # -- and adds avoidable startup latency and file-scan surface.
    reload = os.environ.get("ORION_PACKAGED") != "1"
    config = uvicorn.Config(
        "backend.app:app",
        host=host,
        port=port,
        reload=reload,
        # Without reload_dirs, uvicorn watches the whole CWD -- which is the
        # repo root (backend.rs spawns this from the project root) -- so any
        # frontend build (npm run build, npx tauri build) writing to
        # frontend/dist, frontend/.svelte-kit, or frontend/src-tauri/target
        # triggers spurious backend restarts. Only backend/ and src/ contain
        # Python source that should ever trigger a reload.
        reload_dirs=["backend", "src"] if reload else None,
        log_level="info",
    )
    # What uvicorn.run() does, with a port that is open already. Left to itself, uvicorn opens it
    # in a way that shares it with other programs, and only after the database is open.
    server = uvicorn.Server(config)
    try:
        if reload:
            ChangeReload(config, target=server.run, sockets=[listener]).run()
        else:
            server.run(sockets=[listener])
    except KeyboardInterrupt:
        pass
    if not reload and not server.started:
        sys.exit(3)


if __name__ == "__main__":
    main()
