#!/usr/bin/env bash
# Copy only this application's user units. Never enables or starts them.
set -euo pipefail
if (( $# != 0 )); then printf '%s\n' 'Usage: bash deploy/vps/install-user-services.sh' >&2; exit 2; fi
task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ $task_root != "$HOME/bharat-legal-ai" ]]; then
  printf '%s\n' 'These reviewed units require the repository at ~/bharat-legal-ai.' >&2
  exit 1
fi
task_env="$HOME/.config/bharat-legal-ai/server.env"
if [[ ! -f $task_env || -L $task_env || $(stat -c %a -- "$task_env") != 600 || $(stat -c %u -- "$task_env") != "$(id -u)" ]]; then
  printf '%s\n' 'Create a regular server.env owned by your account with mode 0600 first; see docs/VPS_SETUP.md.' >&2
  exit 1
fi
cd -- "$task_root"
node --env-file="$task_env" --input-type=module -e '
  import { readAccessConfig } from "./Website/backend/src/access.mjs";
  const configuration = readAccessConfig();
  if (configuration.mode !== "public" || process.env.BLA_API_ONLY !== "1") throw new Error("VPS requires authenticated public API-only mode");
  if (configuration.allowedOrigins.some(origin => /FRONTEND_ORIGIN|example\.(com|org)|\.invalid/.test(origin))) throw new Error("Replace the frontend-origin placeholder first");
  if (process.env.LOCAL_LLM_URL !== "http://127.0.0.1:8081") throw new Error("Use the private model on 127.0.0.1:8081 without /v1");
'
task_units="$HOME/.config/systemd/user"
install -d -m 0700 -- "$task_units"
for task_file in deploy/vps/systemd/*; do
  task_destination="$task_units/$(basename -- "$task_file")"
  if [[ -e $task_destination ]] && ! cmp -s -- "$task_file" "$task_destination"; then
    printf 'Existing unit differs; inspect it before replacing: %s\n' "$task_destination" >&2
    exit 1
  fi
done
for task_file in deploy/vps/systemd/*; do install -m 0644 -- "$task_file" "$task_units/"; done
systemctl --user daemon-reload
printf '%s\n' 'Application user units installed. None was started or enabled.' \
  'Review readiness, then start explicitly: systemctl --user start bharat-legal.target' \
  'Inspect: systemctl --user status bharat-legal-*.service --no-pager'
