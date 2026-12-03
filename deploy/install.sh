#!/usr/bin/env bash
# Install or update the bite watcher as a systemd service. Safe to re-run:
# run it again after every code change you want the service to pick up.
#
#   deploy/install.sh            # as george (uses sudo for the system parts)
#
# Layout:
#   /opt/overseer/python   copy of the uv-managed Python 3.12 (the one in ~/.local
#                          is unreadable for other users: /home/george is 0700)
#   /opt/overseer/venv     venv built from requirements.lock
#   /opt/overseer/app      copy of pi/  (owned by george, read-only for the service:
#                          the service user can't modify the code it runs)
#   /var/lib/overseer      event DB, owned by the service user `overseer`
#
# Why a copy instead of running from the repo: the repo is in george's private
# home, and editing it shouldn't change what runs until you deploy.
#
# Upgrading packages: change .venv deliberately, test, then regenerate the lock:
#   .venv/bin/python -c "import importlib.metadata as m; print('\n'.join(sorted(f'{d.metadata[\"Name\"]}=={d.version}' for d in m.distributions())))"
# (keep the two header comment lines) and re-run this script.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
OPT=/opt/overseer
UNIT=overseer-bite-watch.service
ME=$(id -un)

echo "== service user"
if ! id overseer >/dev/null 2>&1; then
    sudo useradd --system --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin overseer
fi
sudo usermod -aG video,audio overseer
# Lets you read the event DB (takes effect at your next login).
sudo usermod -aG overseer "$ME"

echo "== $OPT"
sudo install -d -o "$ME" -g "$ME" -m 755 "$OPT"

if [ ! -x "$OPT/python/bin/python3.12" ]; then
    echo "== copying Python 3.12"
    PY_HOME=$(dirname "$(dirname "$(readlink -f "$REPO/.venv/bin/python")")")
    cp -a "$PY_HOME" "$OPT/python"
fi

if [ ! -x "$OPT/venv/bin/python" ]; then
    echo "== creating venv"
    "$OPT/python/bin/python3.12" -m venv "$OPT/venv"
fi
if ! cmp -s "$REPO/requirements.lock" "$OPT/venv/requirements.lock"; then
    echo "== installing packages (requirements.lock)"
    "$OPT/venv/bin/pip" install --quiet --upgrade pip
    "$OPT/venv/bin/pip" install --quiet -r "$REPO/requirements.lock"
    cp "$REPO/requirements.lock" "$OPT/venv/requirements.lock"
fi

echo "== app code"
rsync -a --delete --exclude '__pycache__' "$REPO/pi/" "$OPT/app/"
for m in hand_landmarker.task face_landmarker.task; do
    [ -f "$OPT/app/models/$m" ] || { echo "Missing pi/models/$m"; exit 1; }
done
# Precompile once here: the service can't write .pyc files into /opt.
"$OPT/venv/bin/python" -m compileall -q "$OPT/app"

echo "== labeling commands (wrong, missed)"
for c in wrong missed; do
    sudo install -m 755 "$REPO/deploy/bin/$c" "/usr/local/bin/$c"
done

echo "== systemd unit"
sudo install -m 644 "$REPO/deploy/$UNIT" "/etc/systemd/system/$UNIT"
for f in overseer-morning-alarm.service overseer-morning-alarm.timer; do
    sudo install -m 644 "$REPO/deploy/$f" "/etc/systemd/system/$f"
done
sudo systemctl daemon-reload
sudo systemctl enable "$UNIT" >/dev/null
sudo systemctl restart "$UNIT"
# Morning alarm: only the timer is enabled; it starts the alarm service at 09:00.
sudo systemctl enable --now overseer-morning-alarm.timer >/dev/null

sleep 3
systemctl --no-pager --lines=15 status "$UNIT" || true
systemctl --no-pager list-timers overseer-morning-alarm.timer || true
echo
echo "Logs:    journalctl -u $UNIT -f"
echo "Summary: $OPT/venv/bin/python $OPT/app/eventlog.py --db /var/lib/overseer/overseer.db"
