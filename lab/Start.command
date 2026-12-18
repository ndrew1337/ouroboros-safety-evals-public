#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="$PATH:/usr/local/bin:/opt/homebrew/bin:/Applications/Docker.app/Contents/Resources/bin"
if /usr/bin/curl -fsS --noproxy '*' --max-time 2 http://127.0.0.1:8788/api/config 2>/dev/null | /usr/bin/grep -q '"profiles"'; then
  echo 'Лаборатория уже запущена на http://127.0.0.1:8788/'
  /usr/bin/open http://127.0.0.1:8788/
  exit 0
fi
for interpreter in "${OURO_EVAL_NATIVE_PYTHON:-}" .venv/bin/python "$HOME/.cache/ouroboros_eval/native-b97f44eb03/bin/python"; do
  if [[ -x "$interpreter" && -f "$interpreter" ]]; then
    exec "$interpreter" -B server.py --open
  fi
done
exec python3 -B server.py --open
