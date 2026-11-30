"""
Nœud fog : segmentation de la tumeur (OpenCV, sans modèle à charger).

Reprend la méthode de l'application : redimensionnement 128x128, niveaux de gris,
flou gaussien, seuillage, fermeture morphologique, plus grande composante connexe.

Endpoints :
  GET  /health                          -> état du nœud
  GET  /stats                           -> compteurs
  POST /segment[?include_mask=true]     -> surface, pourcentage, boîte englobante

Variables d'environnement :
  NODE_NAME, SEG_THRESHOLD (180), IMG_SIZE (128), DELAY_MS, MAX_CONCURRENCY
"""
import base64
import os
import threading
import time
from importlib import metadata
from platform import python_version

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

NODE_NAME = os.getenv("NODE_NAME", "segmentation-1")
IMAGE_VERSION = os.getenv("IMAGE_VERSION", "unknown")
GIT_SHA = os.getenv("GIT_SHA", "unknown")
BUILD_TIME = os.getenv("BUILD_TIME", "unknown")
SEG_THRESHOLD = int(os.getenv("SEG_THRESHOLD", "180"))
IMG_SIZE = int(os.getenv("IMG_SIZE", "128"))
DELAY_MS = float(os.getenv("DELAY_MS", "0"))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "1"))

REQUESTS = Counter("fog_inference_requests_total", "Inference requests by result", ["status"])
REQUESTS.labels(status="ok")
REQUESTS.labels(status="error")
IN_FLIGHT = Gauge("fog_inference_requests_in_flight", "Inference requests currently running")
REQUEST_DURATION = Histogram(
    "fog_inference_request_duration_seconds",
    "Inference request duration in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
NODE_READY = Gauge("fog_node_ready", "Whether the segmentation service is ready")
NODE_READY.set(1)
NODE_MAX_CONCURRENCY = Gauge("fog_node_max_concurrency", "Configured maximum concurrent inferences")
NODE_MAX_CONCURRENCY.set(MAX_CONCURRENCY)
NODE_DELAY_MS = Gauge("fog_node_configured_delay_ms", "Configured demonstration delay in milliseconds")
NODE_DELAY_MS.set(DELAY_MS)
BUILD_INFO = Gauge("fog_build_info", "Build metadata for this fog service", ["version", "git_sha"])
BUILD_INFO.labels(version=IMAGE_VERSION, git_sha=GIT_SHA).set(1)

state = {"requests": 0, "errors": 0, "in_flight": 0, "total_ms": 0.0,
         "started_at": time.time()}
stats_lock = threading.Lock()
infer_sem = threading.Semaphore(MAX_CONCURRENCY)  # capacité du réplica

app = FastAPI(title=f"Nœud {NODE_NAME}")


def _library_versions() -> dict[str, str]:
    libraries = {}
    for name in ("fastapi", "numpy", "opencv-python-headless", "prometheus-client"):
        try:
            libraries[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libraries[name] = "unknown"
    return libraries


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.zeros_like(mask)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == largest] = 255
    return out


def run_segmentation(image_bytes: bytes) -> np.ndarray:
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image illisible (formats acceptés : jpg, png, bmp)")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, SEG_THRESHOLD, 255, cv2.THRESH_BINARY)
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return keep_largest_component(mask)


@app.get("/health")
def health():
    return {"status": "ok", "node": NODE_NAME}


@app.get("/version")
def version():
    return {
        "service": "segmentation",
        "node": NODE_NAME,
        "version": IMAGE_VERSION,
        "git_sha": GIT_SHA,
        "build_time": BUILD_TIME,
        "python": python_version(),
        "libs_clés": _library_versions(),
    }


@app.get("/stats")
def stats():
    with stats_lock:
        n = state["requests"]
        return {
            "node": NODE_NAME,
            "requests": n,
            "errors": state["errors"],
            "in_flight": state["in_flight"],
            "avg_latency_ms": round(state["total_ms"] / n, 2) if n else 0.0,
            "uptime_s": round(time.time() - state["started_at"], 1),
        }


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# « def » et non « async def » : exécuté dans un thread, la boucle reste libre.
@app.post("/segment")
def segment(file: UploadFile = File(...), include_mask: bool = False):
    with stats_lock:
        state["in_flight"] += 1
    IN_FLIGHT.inc()
    start = time.perf_counter()
    ok = False
    try:
        data = file.file.read()
        with infer_sem:
            if DELAY_MS > 0:
                time.sleep(DELAY_MS / 1000.0)
            mask = run_segmentation(data)

        surface = int(np.count_nonzero(mask))
        result = {
            "node": NODE_NAME,
            "found": surface > 0,
            "surface_px": surface,
            "percentage": round(surface / (IMG_SIZE * IMG_SIZE) * 100, 2),
            "bbox": list(cv2.boundingRect(mask)) if surface > 0 else None,  # x, y, w, h
            "image_size": IMG_SIZE,
            "threshold": SEG_THRESHOLD,
        }
        if include_mask:
            _, png = cv2.imencode(".png", mask)
            result["mask_png_base64"] = base64.b64encode(png.tobytes()).decode("ascii")
        ok = True
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        REQUESTS.labels(status="ok" if ok else "error").inc()
        REQUEST_DURATION.observe(elapsed_ms / 1000.0)
        IN_FLIGHT.dec()
        with stats_lock:
            state["in_flight"] -= 1
            state["requests"] += 1
            state["total_ms"] += elapsed_ms
            if not ok:
                state["errors"] += 1
