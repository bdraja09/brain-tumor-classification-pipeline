#!/usr/bin/env python3
"""Vérifie santé, identité de build et exposition des métriques des six nœuds fog."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
NODES = (
    ("machine-a", "detection-1", "detection", 8001),
    ("machine-a", "segmentation-2", "segmentation", 8012),
    ("machine-a", "classification-2", "classification", 8013),
    ("machine-b", "detection-2", "detection", 8011),
    ("machine-b", "segmentation-1", "segmentation", 8002),
    ("machine-b", "classification-1", "classification", 8003),
)
PATHS = ("/health", "/version", "/metrics", "/openapi.json")


def env_file_value(name: str) -> str | None:
    """Lit une variable simple dans .env sans charger de dépendances tierces."""
    path = ROOT / ".env"
    if not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            return value.strip().strip("\"'")
    return None


def local_git_sha() -> str:
    configured = os.environ.get("GIT_SHA", "").strip()
    if configured and configured.lower() != "unknown":
        return configured
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def normalize_host(host: str) -> str:
    host = host.strip().rstrip("/")
    for scheme in ("http://", "https://"):
        if host.startswith(scheme):
            host = host[len(scheme) :]
    return host.strip("/")


def request(base_url: str, path: str, timeout: float) -> tuple[int | None, bytes]:
    try:
        with urlopen(f"{base_url}{path}", timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()
    except (OSError, URLError, TimeoutError):
        return None, b""


def describe_openapi(status: int | None, body: bytes) -> str:
    if status != 200:
        return f"HTTP {status if status is not None else 'injoignable'}"
    try:
        paths = json.loads(body).get("paths", {})
        return ",".join(path for path in ("/detect", "/segment", "/classify") if path in paths) or "aucune route pipeline"
    except (json.JSONDecodeError, AttributeError, TypeError):
        return "JSON invalide"


def check_node(machine: str, node: str, task: str, host: str, port: int, timeout: float) -> dict[str, str | bool]:
    base_url = f"http://{host}:{port}"
    replies = {path: request(base_url, path, timeout) for path in PATHS}
    health_code, _ = replies["/health"]
    version_code, version_body = replies["/version"]
    metrics_code, _ = replies["/metrics"]
    openapi_code, openapi_body = replies["/openapi.json"]
    try:
        version = json.loads(version_body) if version_code == 200 else {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        version = {}

    reachable = any(status is not None for status, _ in replies.values())
    health = "200 OK" if health_code == 200 else (f"HTTP {health_code}" if health_code else "injoignable")
    metrics = "oui" if metrics_code == 200 else f"non ({metrics_code if metrics_code is not None else 'injoignable'})"
    info = {
        "machine": machine,
        "node": node,
        "task": task,
        "reachable": "oui" if reachable else "non",
        "health": health,
        "version": str(version.get("version", "inconnue")),
        "git_sha": str(version.get("git_sha", "unknown")),
        "metrics": metrics,
        "openapi": describe_openapi(openapi_code, openapi_body),
        "ready": health_code == 200,
        "metrics_ok": metrics_code == 200,
        "version_ok": version_code == 200,
    }
    return info


def print_table(rows: list[dict[str, str | bool]], expected_sha: str) -> None:
    headers = ("machine", "node", "task", "joignable", "santé", "version", "git_sha", "/metrics", "routes OpenAPI")
    keys = ("machine", "node", "task", "reachable", "health", "version", "git_sha", "metrics", "openapi")
    rendered = [[str(row[key]) for key in keys] for row in rows]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rendered)) for i in range(len(headers))]
    print(" | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    print("-+-".join("-" * width for width in widths))
    for row in rendered:
        print(" | ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    print(f"SHA local attendu : {expected_sha}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine-b-ip", default=os.getenv("MACHINE_B_IP") or env_file_value("MACHINE_B_IP"))
    parser.add_argument("--machine-a-host", default=os.getenv("MACHINE_A_HOST", "127.0.0.1"))
    parser.add_argument("--timeout", type=float, default=2.0, help="délai maximum par endpoint, en secondes")
    args = parser.parse_args()

    if not args.machine_b_ip:
        parser.error("MACHINE_B_IP est requis (dans .env, l'environnement, ou --machine-b-ip)")
    if args.timeout <= 0:
        parser.error("--timeout doit être supérieur à zéro")

    machine_b_ip = normalize_host(args.machine_b_ip)
    machine_a_host = normalize_host(args.machine_a_host)
    expected_sha = local_git_sha()
    rows = []
    for machine, node, task, port in NODES:
        host = machine_a_host if machine == "machine-a" else machine_b_ip
        rows.append(check_node(machine, node, task, host, port, args.timeout))

    print_table(rows, expected_sha)
    discrepancies = []
    for row in rows:
        reasons = []
        if not row["ready"]:
            reasons.append(f"/health {row['health']}")
        obsolete = False
        if not row["metrics_ok"]:
            reasons.append(f"/metrics {row['metrics']}")
            obsolete = True
        if not row["version_ok"]:
            reasons.append("/version absente ou invalide")
            obsolete = True
        if expected_sha != "unknown" and row["git_sha"] != expected_sha:
            reasons.append(f"git_sha {row['git_sha']} différent du code local")
            obsolete = True
        if reasons:
            if row["machine"] == "machine-b" and obsolete:
                machine_label = "code obsolète sur la machine B"
            elif row["machine"] == "machine-b":
                machine_label = "nœud en anomalie sur la machine B"
            else:
                machine_label = "écart sur la machine A"
            message = f"{machine_label} — {row['node']} : " + "; ".join(reasons)
            print(f"ALERTE : {message}")
            discrepancies.append(message)

    if not discrepancies:
        print("Cluster conforme : santé, /version, /metrics et SHA correspondent.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
