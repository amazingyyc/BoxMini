#!/usr/bin/env bash
set -euo pipefail

PART="${1:-/dev/disk4s3}"
DISK="${PART%s*}"
DEBUGFS="/opt/homebrew/opt/e2fsprogs/sbin/debugfs"

if [[ ! -x "$DEBUGFS" ]]; then
  echo "未找到 debugfs，请先执行: brew install e2fsprogs" >&2
  exit 1
fi

if [[ ! -e "$PART" ]]; then
  echo "未找到分区 $PART，请检查 TF 卡是否插好（可用 diskutil list external 查看）。" >&2
  exit 1
fi

read -r -p "请输入 Wi-Fi 名称 (SSID): " WIFI_SSID
if [[ -z "$WIFI_SSID" ]]; then
  echo "Wi-Fi 名称不能为空。" >&2
  exit 1
fi

read -r -s -p "请输入 Wi-Fi 密码: " WIFI_PSK
echo

TMP_FILE="$(mktemp /tmp/boxmini-wifi.XXXXXX)"
trap 'rm -f "$TMP_FILE"' EXIT

UUID="$(uuidgen | tr '[:upper:]' '[:lower:]')"

cat > "$TMP_FILE" <<EOF
[connection]
id=boxmini-wifi
uuid=${UUID}
type=wifi
autoconnect=true

[wifi]
mode=infrastructure
ssid=${WIFI_SSID}

[wifi-security]
key-mgmt=wpa-psk
psk=${WIFI_PSK}

[ipv4]
method=auto

[ipv6]
method=auto
EOF

diskutil unmountDisk "$DISK" >/dev/null 2>&1 || true

sudo "$DEBUGFS" -w "$PART" <<DBG
rm /etc/NetworkManager/system-connections/boxmini-wifi.nmconnection
write ${TMP_FILE} /etc/NetworkManager/system-connections/boxmini-wifi.nmconnection
set_inode_field /etc/NetworkManager/system-connections/boxmini-wifi.nmconnection mode 0100600
set_inode_field /etc/NetworkManager/system-connections/boxmini-wifi.nmconnection uid 0
set_inode_field /etc/NetworkManager/system-connections/boxmini-wifi.nmconnection gid 0
DBG

echo "Wi-Fi 配置已写入 ${PART}，正在安全弹出 ${DISK} ..."
diskutil eject "${DISK}"
echo "完成！请将 TF 卡插回 Radxa ZERO 3W 并上电。"
