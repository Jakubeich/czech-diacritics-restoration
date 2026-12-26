#!/bin/bash
# Na serveru jako /usr/local/bin/diakritika-deploy (nahraje ho deploy.sh --setup).
# Čte ze vstupu tar.gz z deploy.sh. SSH klíč z GitHubu smí spustit jen tenhle skript, proto se
# docker-compose.yml bere ze serveru (/etc/diakritika), ne z balíčku: ten by jinak mohl kontejneru
# zpřístupnit celý server. Když nová verze nenaběhne, vrátí se předchozí.
set -euo pipefail
APP=/opt/diakritika
PREV=/opt/diakritika.previous
COMPOSE=/etc/diakritika/docker-compose.yml
KEEP=(--exclude=/checkpoints/robeczech/ --exclude=/data/processed/)   # soubory mimo git

exec 9>/var/lock/diakritika-deploy.lock
flock -n 9 || { echo "Jiné nasazení právě běží."; exit 1; }
STAGE=$(mktemp -d /opt/diakritika-release.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT
head -c 400000000 | tar -xzf - --no-same-owner -C "$STAGE"
[ -f "$STAGE/app/server.py" ] && [ -f "$STAGE/frontend/package.json" ] || { echo "Neplatný balíček."; exit 1; }
[ -z "$(find "$STAGE" ! -type f ! -type d -print -quit)" ] || { echo "Balíček obsahuje odkazy."; exit 1; }
if ! cmp -s "$STAGE/deploy/docker-compose.yml" "$COMPOSE"; then
  echo "POZOR: docker-compose.yml se liší od serveru, platí ten na serveru. Nový nahraje deploy.sh --setup."
fi

install_code() { rsync -a --delete "${KEEP[@]}" "$1/" "$APP/"; cp "$COMPOSE" "$APP/deploy/docker-compose.yml"; }
compose() { docker compose -f "$APP/deploy/docker-compose.yml" --progress plain "$@"; }
works() {
  docker exec diakritika-diakritika-web-1 node -e '
    fetch("http://127.0.0.1:3000/restore", {method: "POST", headers: {"content-type": "application/json"},
      body: JSON.stringify({text: "Prilis zlutoucky kun"})}).then(r => r.json())
      .then(r => { console.log(r.text); process.exit(r.text === "Příliš žluťoučký kůň" ? 0 : 1); })
      .catch(e => { console.log(String(e)); process.exit(1); })'
}
start() {
  compose up -d --wait --wait-timeout 240 --remove-orphans || return 1
  for _ in 1 2 3 4 5; do works && return 0; sleep 2; done
  return 1
}

mkdir -p "$PREV"
rsync -a --delete "${KEEP[@]}" "$APP/" "$PREV/"
echo "== Sestavení"
install_code "$STAGE"
if ! compose build; then
  echo "Sestavení selhalo, běžící verze se nezměnila."
  rsync -a --delete "${KEEP[@]}" "$PREV/" "$APP/"
  exit 1
fi
echo "== Spuštění a zkouška"
if ! start; then
  compose logs --tail 40 || true
  echo "Nová verze nefunguje, vracím předchozí."
  rsync -a --delete "${KEEP[@]}" "$PREV/" "$APP/"
  compose build && start && echo "Předchozí verze běží."
  exit 1
fi
compose ps --format '{{.Service}}: {{.Status}}'
docker image prune -f --filter label=com.docker.compose.project=diakritika >/dev/null
echo "== Nasazeno"
