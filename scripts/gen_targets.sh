#!/usr/bin/env bash
# Génère le fichier de cibles Prometheus pour les nœuds de la machine B.
#
# Usage :
#   ./scripts/gen_targets.sh                 # lit MACHINE_B_IP depuis .env
#   ./scripts/gen_targets.sh 192.168.1.42    # IP passée en argument
#
# Le fichier généré (monitoring/prometheus/targets/machine-b.json) est au
# format file_sd_configs JSON. Prometheus le relit automatiquement sans
# redémarrage grâce à refresh_interval.

set -euo pipefail
cd "$(dirname "$0")/.."

IP="${1:-}"

# Si pas d'argument, lire MACHINE_B_IP depuis .env
if [ -z "$IP" ] && [ -f .env ]; then
  IP=$(grep -E '^MACHINE_B_IP=' .env | tail -1 | cut -d'=' -f2 | tr -d ' "'"'"'')
fi

if [ -z "$IP" ]; then
  echo "Erreur : IP de la machine B non trouvée."
  echo "Usage : $0 <IP>  ou  MACHINE_B_IP=x.x.x.x dans .env"
  exit 1
fi

TARGET_FILE="monitoring/prometheus/targets/machine-b.json"
AGENT_TARGET_FILE="monitoring/prometheus/targets/agents/machine-b.json"
mkdir -p "$(dirname "$AGENT_TARGET_FILE")"

cat > "$TARGET_FILE" <<EOF
[
  {
    "targets": ["${IP}:8011"],
    "labels": {"machine": "machine-b", "node": "detection-2", "task": "detection"}
  },
  {
    "targets": ["${IP}:8002"],
    "labels": {"machine": "machine-b", "node": "segmentation-1", "task": "segmentation"}
  },
  {
    "targets": ["${IP}:8003"],
    "labels": {"machine": "machine-b", "node": "classification-1", "task": "classification"}
  }
]
EOF

cat > "$AGENT_TARGET_FILE" <<EOF
[
  {
    "targets": ["${IP}:8090"],
    "labels": {"machine": "machine-b", "node": "agent-b", "task": "orchestration"}
  }
]
EOF

echo "✅ Cibles machine B générées dans ${TARGET_FILE} et ${AGENT_TARGET_FILE} (IP=${IP})"
echo "   Prometheus rechargera automatiquement les cibles."
