#!/usr/bin/env bash
# Merge a nonsecret engine site into Caddy; validate first, never reload/start.
set -euo pipefail
if (( $# != 0 || EUID != 0 )) || [[ -z ${SUDO_USER:-} || ${SUDO_USER:-} == root ]]; then
  printf '%s\n' 'Run: sudo bash deploy/vps/configure-engine-https.sh' >&2
  exit 2
fi
task_user=$SUDO_USER
task_home=$(getent passwd "$task_user" | cut -d: -f6)
task_root="$task_home/bharat-legal-ai"
task_env="$task_home/.config/bharat-legal-ai/server.env"
task_config=/etc/caddy/Caddyfile
task_fragment=/etc/caddy/bharat-legal-ai.caddy
task_import='import /etc/caddy/bharat-legal-ai.caddy'
if [[ ! -x /usr/bin/caddy || ! -f $task_config || -L $task_config || $(stat -c %u "$task_config") != 0 ]]; then
  printf '%s\n' 'Install/review the Ubuntu Caddy service and its regular root-owned Caddyfile first.' >&2
  exit 1
fi
if [[ ! -f $task_env || -L $task_env || $(stat -c %a "$task_env") != 600 || $(stat -c %u "$task_env") != "$(id -u "$task_user")" ]]; then
  printf '%s\n' 'Create the private, account-owned mode-0600 server.env first.' >&2
  exit 1
fi
cd -- "$task_root"
# Only validation outcome is printed; the file contents and secrets are not read
# into shell variables, copied to Caddy or emitted to logs.
runuser -u "$task_user" -- /usr/bin/node --env-file="$task_env" --input-type=module -e '
  import { readAccessConfig } from "./Website/backend/src/access.mjs";
  const access = readAccessConfig();
  if (access.mode !== "public" || process.env.BLA_API_ONLY !== "1" || !access.proxySecret) throw new Error("Engine requires public API-only access and the private Vercel proxy key");
  if (!access.allowedOrigins.includes("https://legal.artofdeduction.com")) throw new Error("Configure the approved frontend origin first");
  if (process.env.PORT !== "3000") throw new Error("Engine proxy expects loopback API port 3000");
'
if systemctl is-active --quiet nginx.service || systemctl is-active --quiet apache2.service; then
  printf '%s\n' 'An existing web server requires a manual proxy review; nothing was changed.' >&2
  exit 1
fi
task_stage=$(mktemp -d /etc/caddy/.bharat-legal-review.XXXXXXXX)
# Keep the candidate beside the original so its pre-existing relative imports
# resolve against /etc/caddy too; a temporary subdirectory could skip them.
task_candidate=$(mktemp /etc/caddy/.Caddyfile.bharat-legal.XXXXXXXX)
task_new_fragment=0
task_keep_fragment=0
cleanup() {
  if (( task_new_fragment && ! task_keep_fragment )); then rm -f -- "$task_fragment"; fi
  rm -f -- "$task_candidate"
  rm -rf -- "$task_stage"
}
trap cleanup EXIT
sed 's/^API_HOST {/legal-engine.artofdeduction.com {/' deploy/vps/Caddyfile.template > "$task_stage/engine.caddy"
if [[ -e $task_fragment || -L $task_fragment ]]; then
  if [[ ! -f $task_fragment || -L $task_fragment ]] || ! cmp -s "$task_stage/engine.caddy" "$task_fragment"; then
    printf '%s\n' 'An existing engine site differs; inspect it before replacing it.' >&2
    exit 1
  fi
else
  install -o root -g root -m 0644 "$task_stage/engine.caddy" "$task_fragment"
  task_new_fragment=1
fi
cp --preserve=mode,ownership,timestamps -- "$task_config" "$task_candidate"
if ! /usr/bin/grep -Fqx -- "$task_import" "$task_config"; then
  printf '\n%s\n' "$task_import" >> "$task_candidate"
fi
# Full configuration validation includes every existing site and the new import.
/usr/bin/caddy validate --config "$task_candidate" --adapter caddyfile
if ! cmp -s "$task_config" "$task_candidate"; then
  task_backup=$(mktemp /etc/caddy/Caddyfile.before-bharat-legal.XXXXXXXX)
  cp --preserve=mode,ownership,timestamps -- "$task_config" "$task_backup"
  mv -- "$task_candidate" "$task_config"
  printf 'Preserved previous proxy configuration: %s\n' "$task_backup"
fi
task_keep_fragment=1
printf '%s\n' 'Validated engine site installed; existing Caddy sites were preserved.' \
  'No proxy reload/start, application start, DNS, SSH or firewall change was performed.' \
  'After DNS and application readiness are checked, run: sudo systemctl reload-or-restart caddy'
