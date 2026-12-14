#!/bin/sh
# Remove the compiler plugin by making macOS boot Apple's last SEALED system snapshot again (the way OpenCore Legacy
# Patcher reverts its root patches). This also drops every other change made to the system volume since that
# snapshot; to restore only our files instead, use rollback.sh.
# RUN WITH: sudo sh revert-sealed.sh   (./install.sh uninstall plugin runs it). Needs authenticated root off, which is
# still the case while the plugin is installed. Nothing changes until the next boot. After that boot, SIP and
# authenticated root may be turned back on (./install.sh uninstall opencore).
set -e

MNT=/System/Volumes/Update/mnt1

[ "$(id -u)" = 0 ] || { echo "run as root: sudo sh $0"; exit 1; }
csrutil authenticated-root status 2>/dev/null | grep -qi disabled || { echo "!! authenticated-root is enabled: the booted system is already Apple's sealed snapshot"; exit 1; }

echo "== 1. find + mount the live System volume =="
SNAP_DEV=$(diskutil info / | awk -F': *' '/Device Node/{print $2}' | tr -d ' ')
SYS_VOL=$(echo "$SNAP_DEV" | sed -E 's/s[0-9]+$//')
diskutil apfs list | grep -q "Disk (Role): *${SYS_VOL#/dev/} (System)" || { echo "!! $SYS_VOL is not System — abort"; exit 1; }
mkdir -p "$MNT"
mount | grep -q " $MNT " && diskutil unmount force "$MNT" 2>/dev/null || true
mount -o nobrowse -t apfs "$SYS_VOL" "$MNT"

echo "== 2. bless Apple's last sealed snapshot =="
if ! bless --mount "$MNT" --bootefi --last-sealed-snapshot; then
  diskutil unmount "$MNT" >/dev/null 2>&1 || true
  echo "!! bless failed — nothing changed. Try tools/irisxe_plugin/rollback.sh instead."; exit 1
fi
sync; diskutil unmount "$MNT" >/dev/null 2>&1 || true
echo "== DONE. Reboot: macOS starts from Apple's sealed snapshot, without the plugin. =="
