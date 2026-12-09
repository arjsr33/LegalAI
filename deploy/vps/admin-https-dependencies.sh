#!/usr/bin/env bash
# Administrator preparation only: Ubuntu Caddy package and this user's linger.
# Does not install a project proxy configuration or start application services.
set -euo pipefail
if (( $# != 0 || EUID != 0 )) || [[ -z ${SUDO_USER:-} || ${SUDO_USER:-} == root ]]; then
  printf '%s\n' 'Run from the normal SSH account: sudo bash deploy/vps/admin-https-dependencies.sh' >&2
  exit 2
fi
source /etc/os-release
if [[ ${ID:-} != ubuntu || ${VERSION_ID:-} != 26.04 ]]; then
  printf '%s\n' 'This script was reviewed for Ubuntu 26.04 only.' >&2
  exit 1
fi
task_user=$SUDO_USER
if ! id -- "$task_user" >/dev/null 2>&1; then
  printf '%s\n' 'The invoking SSH account does not exist.' >&2
  exit 1
fi
if ! dpkg-query -W -f='${Status}' caddy 2>/dev/null | /usr/bin/grep -qx 'install ok installed'; then
  # Ubuntu package scripts may start Caddy. Refuse to contend with any web server.
  if [[ -n $(ss -lntH '( sport = :80 or sport = :443 )') ]] ||
      systemctl is-active --quiet nginx.service || systemctl is-active --quiet apache2.service; then
    printf '%s\n' 'An existing HTTP/HTTPS listener or web server needs a manual configuration review first.' >&2
    exit 1
  fi
  if command -v caddy >/dev/null 2>&1; then
    printf '%s\n' 'An unmanaged Caddy binary exists; inspect its installation before using apt.' >&2
    exit 1
  fi
  apt-get update
  apt-get install --yes --no-install-recommends caddy
fi
if [[ ! -x /usr/bin/caddy ]]; then
  printf '%s\n' 'Expected Ubuntu Caddy binary /usr/bin/caddy is unavailable.' >&2
  exit 1
fi
loginctl enable-linger "$task_user"
/usr/bin/caddy version
loginctl show-user "$task_user" -p Linger
printf '%s\n' 'Caddy and user-manager persistence are prepared.' \
  'The Ubuntu package may have started its default Caddy site; the project HTTPS site and application have not been started by this script.' \
  'SSH, firewall, DNS, existing proxy files and application credentials were not changed.'
