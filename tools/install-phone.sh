#!/bin/sh
# Installs the Laoshi debug build on the phone and gives it the PC server address + key.
# Usage: tools/install-phone.sh   (phone needs Wireless debugging on; it's already paired)
set -eu
ADB="$HOME/Android/Sdk/platform-tools/adb"
DIR=$(cd "$(dirname "$0")/.." && pwd)
DEST=/sdcard/Android/data/org.laoshi.app/files
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
"$ADB" get-state >/dev/null
"$ADB" install -r "$DIR/app/build/outputs/apk/debug/app-debug.apk"
IP=$(ip -4 -o addr show tailscale0 | awk '{print $4}' | cut -d/ -f1)
umask 077
printf '{"url":"http://%s:8790","token":"%s"}\n' "$IP" "$(cat "$HOME/.config/laoshi/token")" > "$TMP/server.json"
"$ADB" shell mkdir -p "$DEST"
"$ADB" push -q "$TMP/server.json" "$DEST/server.json"
"$ADB" shell pm grant org.laoshi.app android.permission.RECORD_AUDIO || true
echo "Installed; server set to http://$IP:8790"
