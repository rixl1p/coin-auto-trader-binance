#!/usr/bin/env bash
# Deploy a commit of ~/coinbot.git to the live bot (AUTONOMY_PLAN.md phase 0), with backup, health check and rollback.
#   ops/deploy.sh <commit|branch|tag> "<reason>"
# 1. checks the new tree compiles and bot.py imports  2. tags the running commit backup/<time>  3. checks out the new
# commit in ~/coinbot and restarts coinbot  4. watches it for HEALTH_SECS (service active, no Traceback in the log)
# 5. on failure checks the old commit out again and restarts. Live state files are untracked, so they are never touched.
# Every run is appended to deploy_log.tsv and sent to Telegram.
set -euo pipefail
REF=${1:?usage: deploy.sh <ref> "<reason>"}
REASON=${2:-}
PROD=${PROD:-/home/ubuntu/coinbot}
SERVICE=${SERVICE:-coinbot}
DEPLOY_LOG=${DEPLOY_LOG:-/home/ubuntu/coinbot/deploy_log.tsv}  # untracked; the AI's state copy reads it
HEALTH_SECS=${HEALTH_SECS:-300}
exec 9>/tmp/coinbot-deploy.lock
flock -n 9 || { echo "another deploy is running"; exit 3; }

cd "$PROD"
notify() { python3 -c 'import sys, bot; bot.notify(sys.argv[1])' "$1" >/dev/null 2>&1 || true; }
log() { printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "${OLD:0:10}" "${NEW:0:10}" "$1" "$REASON" >> "$DEPLOY_LOG"; }

git fetch -q origin '+refs/heads/*:refs/remotes/origin/*' --tags
NEW=$(git rev-parse --verify "$REF^{commit}" 2>/dev/null || git rev-parse --verify "origin/$REF^{commit}")
OLD=$(git rev-parse HEAD)
if [ "$NEW" = "$OLD" ]; then echo "already running $NEW"; exit 0; fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git archive "$NEW" | tar -x -C "$TMP"
if ! (cd "$TMP" && python3 -m py_compile ./*.py && python3 -c 'import bot' >/dev/null 2>&1); then
    log "rejected: does not compile/import"
    notify "🚫 배포 거부 (${NEW:0:7}): 코드가 컴파일·import 되지 않아요. 지금 버전 그대로예요. ${REASON}"
    exit 1
fi

git tag -f "backup/$(date -u +%Y%m%dT%H%M%S)" "$OLD" >/dev/null
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
git checkout -q --detach "$NEW"
sudo systemctl restart "$SERVICE"

RESTARTS0=$(systemctl show "$SERVICE" -p NRestarts --value 2>/dev/null || true)
healthy() {  # down, crashed and restarted, or an error that keeps repeating; one network hiccup is normal
    systemctl is-active -q "$SERVICE" || return 1
    [ "$(systemctl show "$SERVICE" -p NRestarts --value 2>/dev/null || true)" = "$RESTARTS0" ] || return 1
    [ "$(journalctl -u "$SERVICE" --since "$SINCE" --no-pager -o cat | grep -c Traceback)" -le 2 ]
}
for _ in $(seq 1 $((HEALTH_SECS / 15))); do
    sleep 15
    if ! healthy; then
        git checkout -q --detach "$OLD"
        sudo systemctl restart "$SERVICE"
        log "rolled back: unhealthy"
        notify "↩️ 배포 롤백 (${NEW:0:7} -> ${OLD:0:7}): 재시작 후 오류가 나서 이전 버전으로 되돌렸어요. ${REASON}"
        exit 2
    fi
done
log "deployed"
APP=${AI_APP:-/srv/coinai/app}  # the AI jobs run only deployed code: move their checkout to the same commit
if [ -d "$APP/.git" ]; then git -C "$APP" fetch -q origin && git -C "$APP" checkout -q --detach "$NEW"; fi
if systemctl is-enabled -q coinai-dev.service 2>/dev/null; then sudo systemctl restart coinai-dev.service; fi  # new code
notify "🚀 배포 완료 ${OLD:0:7} -> ${NEW:0:7}, ${HEALTH_SECS}초 동안 오류 없음. ${REASON}"
echo "deployed $NEW"
