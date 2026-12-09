#!/usr/bin/env bash
# Run on the Ubuntu VPS after reviewing this file. Does not start the application.
set -euo pipefail

install_caddy=0
if [[ ${1:-} == --with-caddy && $# == 1 ]]; then
  install_caddy=1
elif (( $# != 0 )); then
  printf '%s\n' 'Usage: sudo bash deploy/vps/admin-dependencies.sh [--with-caddy]' >&2
  exit 2
fi
if (( EUID != 0 )); then
  printf '%s\n' 'Administrator privileges are needed to install Ubuntu packages.' \
    'Run: cd "$HOME/bharat-legal-ai" && sudo bash deploy/vps/admin-dependencies.sh' >&2
  exit 1
fi
source /etc/os-release
if [[ ${ID:-} != ubuntu || ${VERSION_ID:-} != 26.04 ]]; then
  printf '%s\n' 'This dependency plan was prepared for Ubuntu 26.04 only.' >&2
  exit 1
fi

packages=(nodejs npm python3-venv libgomp1 poppler-utils)
if (( install_caddy )); then packages+=(caddy); fi
apt-get update
apt-get install --yes --no-install-recommends "${packages[@]}"
node -e 'if (Number(process.versions.node.split(".")[0]) < 22) { console.error("Node.js 22 or newer is required; inspect the configured Ubuntu repositories."); process.exit(1); }'
printf '%s\n' 'Application dependencies installed. No application service, DNS record, firewall rule or SSH setting was changed by this script.'
if (( install_caddy )); then
  printf '%s\n' 'The optional Ubuntu Caddy package may start its default service during package installation. No project proxy configuration was installed.'
fi
