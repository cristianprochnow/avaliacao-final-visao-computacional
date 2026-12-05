#!/bin/bash
# Sobe como root para preparar /cache e em seguida executa o comando
# com o UID:GID do dono do projeto no host. Arquivos criados nos bind
# mounts passam a pertencer a esse usuário, não a root.

set -euo pipefail

if [[ "${VC_ENTRY_DONE:-0}" != "1" ]]; then
  for candidate in /opt/nvidia/nvidia_entrypoint.sh /usr/local/bin/nvidia_entrypoint.sh; do
    if [[ -x "${candidate}" ]]; then
      export VC_ENTRY_DONE=1
      exec "${candidate}" /entrypoint.sh "$@"
    fi
  done
fi

mkdir -p /cache/ultralytics/weights /cache/torch /cache/matplotlib /cache/home /tmp/vc_demo

if [[ "$(id -u)" != "0" ]]; then
  export HOME="${HOME:-/cache/home}"
  cd /app
  exec "$@"
fi

HOST_UID="${HOST_UID:-}"
HOST_GID="${HOST_GID:-}"
if [[ -z "${HOST_UID}" && -e /app/config.yaml ]]; then
  HOST_UID="$(stat -c '%u' /app/config.yaml)"
  HOST_GID="$(stat -c '%g' /app/config.yaml)"
fi
HOST_UID="${HOST_UID:-1000}"
HOST_GID="${HOST_GID:-1000}"

if [[ "${HOST_UID}" == "0" ]]; then
  export HOME=/root
  cd /app
  exec "$@"
fi

if ! getent group "${HOST_GID}" >/dev/null 2>&1; then
  groupadd -g "${HOST_GID}" vcgroup
fi
if ! getent passwd "${HOST_UID}" >/dev/null 2>&1; then
  useradd -u "${HOST_UID}" -g "${HOST_GID}" -o -M -d /cache/home -s /bin/bash vcuser
fi
USER_NAME="$(getent passwd "${HOST_UID}" | cut -d: -f1)"
chown -R "${HOST_UID}:${HOST_GID}" /cache /tmp/vc_demo
export HOME=/cache/home
cd /app
exec runuser -u "${USER_NAME}" --preserve-environment -- "$@"
