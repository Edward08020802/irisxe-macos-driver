#!/bin/sh
# Undo do-install.sh — restore Apple's original libMTLIGCCompilerPlugin.dylib and remove our files + subdir, reseal.
# RUN WITH: sudo sh rollback.sh   (SIP/authenticated-root must still be off.) ./install.sh uninstall plugin does not use
# this: it runs revert-sealed.sh, which boots Apple's sealed snapshot again. Use this one only to keep other changes
# you made to the system volume.
# To re-enable SIP afterwards: ./install.sh uninstall opencore puts csr-active-config and boot-args back; reboot.
# If the new snapshot does not boot: boot macOS Recovery, open Terminal and run
#   bless --mount "/Volumes/<your macOS volume>" --bootefi --last-sealed-snapshot
# Environment: IRISXE_BACKUP_DIR (default build/plugin_backup), NO_REBOOT=1 = do not reboot at the end.
set -e

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BACKUP_DIR=${IRISXE_BACKUP_DIR:-$ROOT/build/plugin_backup}
MNT=/System/Volumes/Update/mnt1
REL=System/Library/Extensions/AppleIntelGraphicsShared.bundle/Contents/MacOS

[ "$(id -u)" = 0 ] || { echo "run as root: sudo sh $0"; exit 1; }

echo "== 1. find + mount live System volume rw =="
SNAP_DEV=$(diskutil info / | awk -F': *' '/Device Node/{print $2}' | tr -d ' ')
SYS_VOL=$(echo "$SNAP_DEV" | sed -E 's/s[0-9]+$//')
diskutil apfs list | grep -q "Disk (Role): *${SYS_VOL#/dev/} (System)" || { echo "!! $SYS_VOL is not System — abort"; exit 1; }
mkdir -p "$MNT"
mount | grep -q " $MNT " && diskutil unmount force "$MNT" 2>/dev/null || true
mount -o nobrowse -t apfs "$SYS_VOL" "$MNT"

BUNDLE="$MNT/$REL"
PLUG="$BUNDLE/libMTLIGCCompilerPlugin.dylib"
REAL="$BUNDLE/irisxe_real"

echo "== 2. restore Apple's original to the canonical path =="
if [ -f "$REAL/libMTLIGCCompilerPlugin.dylib" ]; then
  cp -X "$REAL/libMTLIGCCompilerPlugin.dylib" "$PLUG"
elif [ -f "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib" ]; then
  cp -X "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib" "$PLUG"
elif [ -f "$BACKUP_DIR/libMTLIGCCompilerPlugin.APPLE-ORIG.dylib" ]; then
  cp -X "$BACKUP_DIR/libMTLIGCCompilerPlugin.APPLE-ORIG.dylib" "$PLUG"
else
  echo "!! no original found to restore — aborting"; diskutil unmount "$MNT" 2>/dev/null||true; exit 1
fi

echo "== 3. remove our files + subdir =="
rm -rf "$REAL"
rm -f "$BUNDLE/libxlat.dylib" "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib"
# (no codesign here: the restored file is Apple's own, with Apple's signature)
find "$BUNDLE" -name '._*' -delete 2>/dev/null || true
ls -l "$PLUG"; ls -ld "$REAL" 2>&1 | head -1

echo "== 4. bless a fresh snapshot with Apple's original restored =="
if ! bless --folder "$MNT/System/Library/CoreServices" --bootefi --create-snapshot; then
  echo "!! bless failed — NOT rebooting. Investigate."; exit 1
fi

if [ "${NO_REBOOT:-0}" = 1 ]; then
  sync; diskutil unmount "$MNT" >/dev/null 2>&1 || true
  echo "== DONE. Reboot to use the new snapshot. =="; exit 0
fi
echo "== DONE. Rebooting in 6s (Ctrl-C to cancel). =="
sync; sleep 6
reboot
