# Diagnostic et mise à jour du cluster Fog

## Diagnostic du 404 sur la machine B

### Depuis la machine A

La commande ci-dessous interroge chaque port publié sur B. Elle affiche les en-têtes HTTP et les corps de `/health`, `/metrics`, `/openapi.json` et `/stats`.

```bash
B="${MACHINE_B_IP:-}"
if [ -z "$B" ]; then
  read -r -p "Adresse Tailscale de la machine B : " B
fi
for spec in detection-2:8011 segmentation-1:8002 classification-1:8003; do
  node=${spec%%:*}
  port=${spec##*:}
  echo "===== $node — $B:$port ====="
  for path in health metrics openapi.json stats; do
    echo "--- /$path"
    curl -sS --connect-timeout 3 --max-time 8 -i "http://${B}:${port}/${path}" || true
  done
done
```

Un 404 sur `/metrics` signifie que le serveur qui répond sur ce port n’expose pas cette route. L’absence de `/metrics` dans la liste `paths` d’OpenAPI ne suffit pas à le conclure : le code actuel retire volontairement `/metrics` du schéma avec `include_in_schema=False`. Les routes d’inférence (`/detect`, `/segment`, `/classify`) permettent de vérifier quel service répond.

### Depuis la machine B (PowerShell)

Adaptez seulement le chemin de `Set-Location` si le dépôt est ailleurs.

```powershell
Set-Location "$HOME\brain-tumor-classification\brain-tumor-classification-pipeline"

docker ps --format "table {{.Names}}\t{{.Image}}\t{{.Ports}}\t{{.Status}}"
docker compose -f docker-compose.yml -f fog/docker-compose.dev.yml --profile machine-b images

$nodes = @("detection-2", "segmentation-1", "classification-1")
foreach ($node in $nodes) {
  Write-Output "===== $node ====="
  docker inspect --format '{{.Name}} container_created={{.Created}} started={{.State.StartedAt}} config_image={{.Config.Image}} image_id={{.Image}}' $node
  $imageId = docker inspect --format '{{.Image}}' $node
  docker image inspect --format '{{.Id}} image_created={{.Created}} tags={{json .RepoTags}}' $imageId
  docker exec $node sh -c 'grep -ni metrics /app/main.py || true'
}

git log -1 --format='%H %s'
git status --short
Select-String -Path fog\detection\main.py,fog\segmentation\main.py,fog\classification\main.py -Pattern '/metrics|prometheus_client'
```

`docker ps` vérifie quels conteneurs possèdent les ports publiés. `docker inspect` relie chaque conteneur à son image et à son identifiant; `docker image inspect` fournit la date de création de cette image. Le `grep` dans `/app/main.py` vérifie le code inclus dans le conteneur, tandis que `Select-String` vérifie la copie du dépôt sur B. `git status --short` indique si le code local de B contient des modifications non commités.

Interprétation : si `/metrics` figure dans le dépôt de B mais pas dans `/app/main.py`, l’image lancée est ancienne. Si le code est dans l’image mais que le port hôte répond encore 404, comparez les noms et ports de `docker ps` : un autre processus ou un mappage différent répond probablement. La date de création est un indice de version, pas une preuve à elle seule.

## Publier et déployer une version sur B

Le workflow GitHub Actions `.github/workflows/publish-fog-images.yml` publie les images des services lorsque vous poussez un tag `v*`. Il utilise le `GITHUB_TOKEN` automatique d’Actions; aucun secret de dépôt à créer n’est nécessaire. Pour que B puisse tirer les images sans connexion, les paquets GHCR doivent être publics. Les paquets publics GHCR acceptent les téléchargements anonymes.

Depuis A ou une machine de développement, créez et poussez un tag après les commits voulus, puis attendez la fin du workflow Actions :

```bash
git tag -a v1.0.0 -m "Release v1.0.0"
git push origin v1.0.0
```

Sur B, après que les images `v1.0.0` sont publiées :

```powershell
Set-Location "$HOME\brain-tumor-classification\brain-tumor-classification-pipeline"
git pull
$env:FOG_IMAGE_TAG = "v1.0.0"
docker compose -f docker-compose.registry.yml pull
docker compose -f docker-compose.registry.yml up -d --force-recreate
```

Ce Compose tire les images GHCR des trois nœuds pipeline et de `agent-b`. Il conserve les ports déjà utilisés par B (`8011`, `8002`, `8003` et `8090` pour l’agent), n’ajoute aucun port et monte les modèles locaux en lecture seule. Après le redémarrage de B, lancez le contrôle depuis A. La commande demande son adresse Tailscale si `MACHINE_B_IP` n’est pas déjà défini dans l’environnement :

```bash
MACHINE_B_IP="${MACHINE_B_IP:-}"
if [ -z "$MACHINE_B_IP" ]; then
  read -r -p "Adresse Tailscale de la machine B : " MACHINE_B_IP
fi
python3 scripts/check_cluster.py --machine-b-ip "$MACHINE_B_IP"
```

Le vérificateur interroge les six nœuds sur `/health`, `/version`, `/metrics` et `/openapi.json`. Il signale explicitement « code obsolète sur la machine B » si `/metrics` est absent ou si le SHA Git annoncé diffère du `HEAD` local. Il quitte avec un code non nul dès qu’il détecte un écart.

Pour qu’un build local de A déclare le même SHA que le dépôt, passez les métadonnées au build Compose :

```bash
export IMAGE_VERSION=dev
export GIT_SHA="$(git rev-parse HEAD)"
export BUILD_TIME="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
COMPOSE_PROFILES=machine-a,monitoring docker compose \
  -f docker-compose.yml \
  -f fog/docker-compose.dev.yml \
  up -d --build
```

Ces valeurs sont des arguments de build et ne contiennent ni secrets ni données de modèle.
