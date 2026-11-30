"""
Nœud fog : détection de tumeur (CNN binaire, entrée 128x128 en niveaux de gris).

Endpoints :
  GET  /health   -> état du nœud (503 si le modèle n'est pas chargé)
  GET  /stats    -> compteurs (requêtes, erreurs, en cours, latence moyenne)
  POST /detect   -> reçoit une image (multipart), renvoie la probabilité de tumeur

Variables d'environnement (voir .env.example) :
  NODE_NAME      nom affiché dans les réponses (ex. detection-1)
  MODEL_PATH     chemin du modèle .h5 dans le conteneur
  DET_THRESHOLD  seuil de décision (0.4, comme dans l'application)
  TF_THREADS     nombre de threads TensorFlow (aligné sur les CPU du conteneur)
  DELAY_MS       délai artificiel par requête, pour rendre la répartition visible en démo
  MAX_CONCURRENCY nombre d'inférences simultanées par réplica (1 par défaut)
"""
import os
import threading
import time
from contextlib import asynccontextmanager
from importlib import metadata
from platform import python_version

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

NODE_NAME = os.getenv("NODE_NAME", "detection-1")
IMAGE_VERSION = os.getenv("IMAGE_VERSION", "unknown")
GIT_SHA = os.getenv("GIT_SHA", "unknown")
BUILD_TIME = os.getenv("BUILD_TIME", "unknown")
MODEL_PATH = os.getenv("MODEL_PATH", "/models/tumor_detection_model.h5")
THRESHOLD = float(os.getenv("DET_THRESHOLD", "0.4"))
DEFAULT_SIZE = int(os.getenv("IMG_SIZE", "128"))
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
NODE_READY = Gauge("fog_node_ready", "Whether the detection model loaded successfully")
NODE_READY.set(0)
NODE_MAX_CONCURRENCY = Gauge("fog_node_max_concurrency", "Configured maximum concurrent inferences")
NODE_MAX_CONCURRENCY.set(MAX_CONCURRENCY)
NODE_DELAY_MS = Gauge("fog_node_configured_delay_ms", "Configured demonstration delay in milliseconds")
NODE_DELAY_MS.set(DELAY_MS)
BUILD_INFO = Gauge("fog_build_info", "Build metadata for this fog service", ["version", "git_sha"])
BUILD_INFO.labels(version=IMAGE_VERSION, git_sha=GIT_SHA).set(1)

# Limiter les threads TensorFlow : le conteneur n'a qu'une part du processeur
try:
    n_threads = int(os.getenv("TF_THREADS", "1"))
    tf.config.threading.set_intra_op_parallelism_threads(n_threads)
    tf.config.threading.set_inter_op_parallelism_threads(n_threads)
except RuntimeError:
    pass

state = {
    "model": None,
    "img_size": DEFAULT_SIZE,
    "requests": 0,
    "errors": 0,
    "in_flight": 0,
    "total_ms": 0.0,
    "started_at": time.time(),
}
stats_lock = threading.Lock()
infer_sem = threading.Semaphore(MAX_CONCURRENCY)  # capacité du réplica


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Chargement unique au démarrage du conteneur
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        shape = model.input_shape  # attendu : (None, 128, 128, 1)
        if shape and len(shape) == 4 and shape[1]:
            state["img_size"] = int(shape[1])
        size = state["img_size"]
        # Inférence à blanc : la première prédiction est toujours plus lente
        model(np.zeros((1, size, size, 1), dtype=np.float32), training=False)
        state["model"] = model
        NODE_READY.set(1)
        print(f"[{NODE_NAME}] Modèle chargé : {MODEL_PATH} "
              f"(entrée {shape}, seuil {THRESHOLD})", flush=True)
    except Exception as e:
        NODE_READY.set(0)
        print(f"[{NODE_NAME}] ERREUR chargement du modèle ({MODEL_PATH}) : {e}", flush=True)
    yield


app = FastAPI(title=f"Nœud {NODE_NAME}", lifespan=lifespan)


def _library_versions() -> dict[str, str]:
    libraries = {}
    for name in ("fastapi", "tensorflow-cpu", "numpy", "opencv-python-headless", "prometheus-client"):
        try:
            libraries[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libraries[name] = "unknown"
    return libraries


def preprocess(image_bytes: bytes, size: int) -> np.ndarray:
    """Même préparation que l'application : couleur -> redimension -> gris -> [0,1]."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image illisible (formats acceptés : jpg, png, bmp)")
    img = cv2.resize(img, (size, size))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x = gray.astype(np.float32) / 255.0
    return x.reshape(1, size, size, 1)


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return {"status": "ok", "node": NODE_NAME}


@app.get("/version")
def version():
    return {
        "service": "detection",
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


# « def » et non « async def » : FastAPI exécute la fonction dans un thread,
# la boucle d'événements reste libre pendant le calcul.
@app.post("/detect")
def detect(file: UploadFile = File(...)):
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    with stats_lock:
        state["in_flight"] += 1
    IN_FLIGHT.inc()
    start = time.perf_counter()
    ok = False
    try:
        x = preprocess(file.file.read(), state["img_size"])
        with infer_sem:
            if DELAY_MS > 0:
                time.sleep(DELAY_MS / 1000.0)
            pred = model(x, training=False).numpy()
        prob = float(np.ravel(pred)[0])
        tumor = prob > THRESHOLD
        ok = True
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "node": NODE_NAME,
            "tumor": tumor,
            "probability": round(prob, 4),
            "confidence": round((prob if tumor else 1.0 - prob) * 100, 1),
            "threshold": THRESHOLD,
            "latency_ms": round(elapsed_ms, 2),
        }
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
