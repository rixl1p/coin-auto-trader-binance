#!/usr/bin/env bash
# One-time (idempotent) server setup for the AI improvement system, AUTONOMY_PLAN.md phase 0. Run: sudo bash ops/setup_ai_host.sh
# - 2 GB swap: the 1 GB box keeps the trading bot alive while AI jobs run
# - user 'coinai' for every AI job: no sudo, not in group ubuntu, cannot enter /home/ubuntu (so never reads .env)
# - /srv/git/coinbot.git      canonical repo (ubuntu, read-only for coinai). The PC pushes here, deploys fetch here
# - /srv/coinai/repo.git      the AI's own repo (coinai): it pushes ai/* branches here; ubuntu only reads it
# - /srv/coinai/live          5-minute read-only copy of the bot's state files, .env excluded (timer runs as ubuntu)
# - /srv/coinai/outbox        the AI's requests (parameter changes, deploy requests); applied only by ubuntu-side checks
# - /srv/coinai/venv          Python with numpy for backtests (the live bot stays standard-library only)
set -euo pipefail
cd /  # sudo -u coinai must not start in a directory it cannot read

if ! swapon --show | grep -q /swapfile; then
    fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
    grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
sysctl -q vm.swappiness=10 && echo 'vm.swappiness=10' > /etc/sysctl.d/90-coinbot-swap.conf

dpkg -s python3.12-venv >/dev/null 2>&1 || DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3.12-venv >/dev/null

id coinai >/dev/null 2>&1 || useradd -m -s /bin/bash coinai

install -d -o ubuntu -g ubuntu -m 755 /srv/git /srv/coinai /srv/coinai/live
install -d -o coinai -g coinai -m 755 /srv/coinai/outbox
install -d -o coinai -g coinai -m 750 /srv/coinai/work /srv/coinai/db /srv/coinai/work/dev
install -d -o ubuntu -g ubuntu -m 755 /srv/coinai/approved  # strategies the owner approved: the bot writes, AI reads
if [ -d /home/ubuntu/coinbot.git ] && [ ! -d /srv/git/coinbot.git ]; then
    mv /home/ubuntu/coinbot.git /srv/git/coinbot.git
fi
git --git-dir=/srv/git/coinbot.git symbolic-ref HEAD refs/heads/main
sudo -u ubuntu git -C /home/ubuntu/coinbot remote set-url origin /srv/git/coinbot.git
if [ ! -f /srv/coinai/repo.git/HEAD ]; then
    install -d -o coinai -g coinai -m 755 /srv/coinai/repo.git
    sudo -u coinai git init -q --bare -b main /srv/coinai/repo.git
fi
sudo -u ubuntu git config --global --add safe.directory /srv/coinai/repo.git
sudo -u coinai git config --global --add safe.directory /srv/git/coinbot.git

if [ ! -x /srv/coinai/venv/bin/python ]; then
    install -d -o coinai -g coinai -m 755 /srv/coinai/venv
    sudo -u coinai python3 -m venv /srv/coinai/venv
    sudo -u coinai /srv/coinai/venv/bin/pip install -q numpy
fi

if [ ! -d /srv/coinai/app/.git ]; then  # the AI jobs' code: the deployed commit, read-only for coinai
    sudo -u ubuntu git clone -q /srv/git/coinbot.git /srv/coinai/app
    sudo -u ubuntu git -C /srv/coinai/app checkout -q --detach "$(sudo -u ubuntu git -C /home/ubuntu/coinbot rev-parse HEAD)"
fi
if [ -f /home/ubuntu/deploy_log.tsv ]; then
    sudo -u ubuntu sh -c 'cat /home/ubuntu/deploy_log.tsv >> /home/ubuntu/coinbot/deploy_log.tsv && rm /home/ubuntu/deploy_log.tsv'
fi

cat > /etc/systemd/system/coinai-hourly.service <<'EOF'
[Unit]
Description=AI system: market regime + trade data (ai_market.py, ai_data.py)
After=network-online.target

[Service]
Type=oneshot
User=coinai
WorkingDirectory=/srv/coinai/app
Environment=PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
Nice=15
MemoryMax=350M
CPUQuota=60%
TimeoutStartSec=50min
ExecStart=/srv/coinai/venv/bin/python ai_market.py
ExecStart=/srv/coinai/venv/bin/python ai_data.py
EOF
cat > /etc/systemd/system/coinai-hourly.timer <<'EOF'
[Unit]
Description=AI system data jobs, 7 minutes past every hour

[Timer]
OnCalendar=*-*-* *:07:00
Persistent=true

[Install]
WantedBy=timers.target
EOF

cat > /etc/systemd/system/coinai-daily.service <<'EOF'
[Unit]
Description=AI system: daily exit tuning and analysis report (ai_tune.py, ai_analyst.py)
After=coinai-hourly.service

[Service]
Type=oneshot
User=coinai
WorkingDirectory=/srv/coinai/app
Environment=PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
Nice=15
MemoryMax=350M
CPUQuota=60%
TimeoutStartSec=50min
ExecStart=/srv/coinai/venv/bin/python ai_tune.py
ExecStart=/srv/coinai/venv/bin/python ai_analyst.py
EOF
cat > /etc/systemd/system/coinai-daily.timer <<'EOF'
[Unit]
Description=AI daily report at 00:30 KST (15:30 UTC)

[Timer]
OnCalendar=*-*-* 15:30:00 UTC
Persistent=true

[Install]
WantedBy=timers.target
EOF

cat > /etc/systemd/system/coinai-snapshot.service <<'EOF'
[Unit]
Description=Copy the bot's state files (no secrets) for the AI jobs

[Service]
Type=oneshot
User=ubuntu
Nice=10
ExecStart=/usr/bin/rsync -a --delete --exclude=.env --exclude=.git --exclude=__pycache__ /home/ubuntu/coinbot/ /srv/coinai/live/
EOF
cat > /etc/systemd/system/coinai-snapshot.timer <<'EOF'
[Unit]
Description=Bot state copy for the AI jobs, every 5 minutes

[Timer]
OnBootSec=2min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
EOF

cat > /etc/systemd/system/coinai-signals.service <<'EOF'
[Unit]
Description=AI system: signals of the owner-approved AI strategies (ai_signals.py)

[Service]
Type=oneshot
User=coinai
WorkingDirectory=/srv/coinai/app
Environment=PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
Nice=10
MemoryHigh=400M
TimeoutStartSec=12min
ExecStart=/srv/coinai/venv/bin/python ai_signals.py
EOF
cat > /etc/systemd/system/coinai-signals.timer <<'EOF'
[Unit]
Description=AI strategy signals, 80 seconds after every 15m close

[Timer]
OnCalendar=*-*-* *:01,16,31,46:20

[Install]
WantedBy=timers.target
EOF

cat > /etc/systemd/system/coinai-dev.service <<'EOF'
[Unit]
Description=AI system: strategy competition back to back, Claude + Gemini writers, fixed judge, cross review (ai_dev.py)
After=network-online.target

[Service]
Type=simple
User=coinai
WorkingDirectory=/srv/coinai/app
Environment=PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
Nice=19
CPUQuota=40%
MemoryHigh=600M
Restart=always
RestartSec=5min
ExecStart=/srv/coinai/venv/bin/python ai_dev.py --loop

[Install]
WantedBy=multi-user.target
EOF
if [ -f /etc/systemd/system/coinai-dev.timer ]; then  # once a day until 2026-11-30, now a loop
    systemctl disable --now coinai-dev.timer >/dev/null 2>&1 || true
    rm -f /etc/systemd/system/coinai-dev.timer
fi

cat > /etc/systemd/system/coinbot-watchdog.service <<'EOF'
[Unit]
Description=Watchdog: restarts a hung bot, alerts on disk / memory / AI jobs / clock (ops/watchdog.py)

[Service]
Type=oneshot
User=ubuntu
WorkingDirectory=/home/ubuntu/coinbot
Environment=PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
TimeoutStartSec=3min
ExecStart=/usr/bin/python3 ops/watchdog.py
EOF
cat > /etc/systemd/system/coinbot-watchdog.timer <<'EOF'
[Unit]
Description=Bot watchdog every 2 minutes

[Timer]
OnBootSec=5min
OnUnitActiveSec=2min

[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now coinai-snapshot.timer coinai-hourly.timer coinai-daily.timer coinai-signals.timer \
    coinbot-watchdog.timer >/dev/null
systemctl enable coinai-dev.service >/dev/null
systemctl restart coinai-dev.service  # picks up the deployed code
systemctl start coinai-snapshot.service
echo "setup done"
