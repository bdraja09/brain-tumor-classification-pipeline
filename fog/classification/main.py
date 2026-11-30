"""
Nœud fog : classification (HOG + Random Forest).

Endpoints :
  GET  /health    -> état du nœud (503 si le modèle n'est pas chargé)
  GET  /stats     -> compteurs simples (requêtes, erreurs, en cours, latence moyenne)
  POST /classify  -> reçoit une image (multipart), renvoie les probabilités des 4 classes

Variables d'environnement : NODE_NAME, MODEL_PATH, RF_N_JOBS, DELAY_MS, MAX_CONCURRENCY
"""
import os
import threading
import time
from contextlib import asynccontextmanager
from importlib import metadata
from platform import python_version

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from skimage.feature import hog

NODE_NAME = os.getenv("NODE_NAME", "classification-1")
IMAGE_VERSION = os.getenv("IMAGE_VERSION", "unknown")
GIT_SHA = os.getenv("GIT_SHA", "unknown")
BUILD_TIME = os.getenv("BUILD_TIME", "unknown")
MODEL_PATH = os.getenv("MODEL_PATH", "/models/brain_tumor_rf/random_forest.joblib")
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
NODE_READY = Gauge("fog_node_ready", "Whether the classification model loaded successfully")
NODE_READY.set(0)
NODE_MAX_CONCURRENCY = Gauge("fog_node_max_concurrency", "Configured maximum concurrent inferences")
NODE_MAX_CONCURRENCY.set(MAX_CONCURRENCY)
NODE_DELAY_MS = Gauge("fog_node_configured_delay_ms", "Configured demonstration delay in milliseconds")
NODE_DELAY_MS.set(DELAY_MS)
BUILD_INFO = Gauge("fog_build_info", "Build metadata for this fog service", ["version", "git_sha"])
BUILD_INFO.labels(version=IMAGE_VERSION, git_sha=GIT_SHA).set(1)

# Doit rester identique au notebook d'entraînement
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
HOG_SIZE = (96, 96)

state = {
    "model": None,
    "requests": 0,
    "errors": 0,
    "in_flight": 0,
    "total_ms": 0.0,
    "started_at": time.time(),
}
lock = threading.Lock()
infer_sem = threading.Semaphore(MAX_CONCURRENCY)  # capacité du réplica


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Le modèle est chargé une seule fois au démarrage du conteneur
    try:
        model = joblib.load(MODEL_PATH)
        # Un seul thread par requête : le CPU du conteneur est limité
        model.n_jobs = int(os.getenv("RF_N_JOBS", "1"))
        state["model"] = model
        NODE_READY.set(1)
        print(f"[{NODE_NAME}] Modèle chargé : {MODEL_PATH} "
              f"({model.n_features_in_} features)", flush=True)
    except Exception as e:
        NODE_READY.set(0)
        print(f"[{NODE_NAME}] ERREUR chargement du modèle ({MODEL_PATH}) : {e}", flush=True)
    yield


app = FastAPI(title=f"Nœud {NODE_NAME}", lifespan=lifespan)


def _library_versions() -> dict[str, str]:
    libraries = {}
    for name in ("fastapi", "numpy", "opencv-python-headless", "scikit-image", "joblib", "prometheus-client"):
        try:
            libraries[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libraries[name] = "unknown"
    return libraries


def extract_features(image_bytes: bytes) -> np.ndarray:
    """HOG identique au notebook : image grise 96x96 -> (1, 4356)."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image illisible (formats acceptés : jpg, png, bmp)")
    img = cv2.resize(img, HOG_SIZE)
    feats = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    return feats.astype(np.float32).reshape(1, -1)


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return {"status": "ok", "node": NODE_NAME}


@app.get("/version")
def version():
    return {
        "service": "classification",
        "node": NODE_NAME,
        "version": IMAGE_VERSION,
        "git_sha": GIT_SHA,
        "build_time": BUILD_TIME,
        "python": python_version(),
        "libs_clés": _library_versions(),
    }


@app.get("/stats")
def stats():
    with lock:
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


# Fonction « def » (et non « async def ») : FastAPI l'exécute dans un thread,
# ce qui évite de bloquer la boucle d'événements pendant le calcul.
@app.post("/classify")
def classify(file: UploadFile = File(...)):
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    with lock:
        state["in_flight"] += 1
    IN_FLIGHT.inc()
    start = time.perf_counter()
    ok = False
    try:
        X = extract_features(file.file.read())
        if X.shape[1] != model.n_features_in_:
            raise ValueError(
                f"{X.shape[1]} features calculées, {model.n_features_in_} attendues"
            )
        with infer_sem:
            if DELAY_MS > 0:
                time.sleep(DELAY_MS / 1000.0)
            proba = model.predict_proba(X)[0]
        idx = int(np.argmax(proba))
        ok = True
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "node": NODE_NAME,
            "label": CLASSES[idx],
            "confidence": round(float(proba[idx]) * 100, 1),
            "probabilities": {c: round(float(p) * 100, 1) for c, p in zip(CLASSES, proba)},
            "latency_ms": round(elapsed_ms, 2),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        REQUESTS.labels(status="ok" if ok else "error").inc()
        REQUEST_DURATION.observe(elapsed_ms / 1000.0)
        IN_FLIGHT.dec()
        with lock:
            state["in_flight"] -= 1
            state["requests"] += 1
            state["total_ms"] += elapsed_ms
            if not ok:
                state["errors"] += 1
