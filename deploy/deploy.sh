#!/usr/bin/env bash
# Nasazení posledního commitu na server; totéž spouští GitHub Action „Nasadit na server“.
#   deploy/deploy.sh root@server            nahraje kód a modely z gitu, server je sestaví a spustí
#   deploy/deploy.sh --setup root@server    jednou předem (a po změně docker-compose.yml nebo skriptu
#                                           server-deploy.sh): nastaví server a nahraje soubory mimo git
# Volby pro ssh:  SSH_OPTS="-i ~/.ssh/klic"
set -euo pipefail
cd "$(dirname "$0")/.."
SSH="ssh ${SSH_OPTS:-}"

if [ "${1:-}" = --setup ]; then
  SERVER=${2:?použití: deploy/deploy.sh --setup root@server}
  $SSH "$SERVER" 'mkdir -p /opt/diakritika/checkpoints /opt/diakritika/data/processed /etc/diakritika'
  rsync -a -e "$SSH" checkpoints/robeczech "$SERVER:/opt/diakritika/checkpoints/"
  rsync -a -e "$SSH" data/processed/test.txt "$SERVER:/opt/diakritika/data/processed/"
  rsync -a -e "$SSH" deploy/docker-compose.yml "$SERVER:/etc/diakritika/docker-compose.yml"
  $SSH "$SERVER" 'cat > /usr/local/bin/diakritika-deploy.new && chmod 755 /usr/local/bin/diakritika-deploy.new &&
    mv /usr/local/bin/diakritika-deploy.new /usr/local/bin/diakritika-deploy' < deploy/server-deploy.sh
  echo "Server je připravený."; exit
fi

SERVER=${1:?použití: deploy/deploy.sh root@server}
git archive --format=tar.gz HEAD app src frontend deploy data/ood \
  data/domains/zpravodajstvi.txt data/domains/prednasky.txt \
  checkpoints/{bilstm_mix3.pt,transformer_mix3.pt,dictionary_mix.json.gz,lexicon.json.gz,bigram_lm.npz} \
  experiments/results/{metrics,finetune}.json |
  $SSH "$SERVER" /usr/local/bin/diakritika-deploy
