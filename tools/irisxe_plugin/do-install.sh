#!/bin/sh
# IrisXe compiler-plugin installer (milestone 8). RUN WITH: sudo sh do-install.sh   (./install.sh install plugin runs it)
# PREREQUISITE (OpenCore config): SIP off + authenticated-root off (csr-active-config=ff0f0000) and
# amfi_get_out_of_my_way=1 in boot-args, already booted with them. Then run this.
# Environment: IRISXE_PLUGIN_SRC = folder with the built libMTLIGCCompilerPlugin.dylib + libxlat.dylib (default
# build/irisxe_plugin of this repository), IRISXE_BACKUP_DIR = where an off-volume copy of Apple's plugin is kept
# (default build/plugin_backup), NO_REBOOT=1 = do not reboot at the end.
#
# Layout (why): Apple's libMTLIGCCompilerPlugin.dylib finds its backend libigc.dylib by dladdr(self) + string-
# replacing "libMTLIGCCompilerPlugin.dylib"->"libigc.dylib" in its OWN path. So the original must keep that exact
# filename and have libigc.dylib beside it. We therefore keep the original under its real name in a subdirectory
# "irisxe_real/" with libigc.dylib + libISAProfilerDyn.dylib symlinked in, install OUR wrapper at the canonical
# path, and put libxlat.dylib next to the wrapper. macOS boots a sealed snapshot, so we mount the live System
# volume, edit it, and bless a new snapshot. Reversible with rollback.sh.
set -e

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC=${IRISXE_PLUGIN_SRC:-$ROOT/build/irisxe_plugin}
BACKUP_DIR=${IRISXE_BACKUP_DIR:-$ROOT/build/plugin_backup}
MNT=/System/Volumes/Update/mnt1
REL=System/Library/Extensions/AppleIntelGraphicsShared.bundle/Contents/MacOS

[ "$(id -u)" = 0 ] || { echo "run as root: sudo sh $0"; exit 1; }

echo "== 0. preflight =="
csrutil authenticated-root status 2>/dev/null | grep -qi disabled || { echo "!! authenticated-root NOT disabled: boot with csr-active-config=ff0f0000 first (./install.sh opencore sets it)"; exit 1; }
[ -f "$SRC/libMTLIGCCompilerPlugin.dylib" ] || { echo "missing $SRC/libMTLIGCCompilerPlugin.dylib"; exit 1; }
[ -f "$SRC/libxlat.dylib" ] || { echo "missing $SRC/libxlat.dylib"; exit 1; }

echo "== 1. find + mount live System volume rw =="
SNAP_DEV=$(diskutil info / | awk -F': *' '/Device Node/{print $2}' | tr -d ' ')
SYS_VOL=$(echo "$SNAP_DEV" | sed -E 's/s[0-9]+$//')
diskutil apfs list | grep -q "Disk (Role): *${SYS_VOL#/dev/} (System)" || { echo "!! $SYS_VOL is not System — abort"; exit 1; }
mkdir -p "$MNT"
mount | grep -q " $MNT " && diskutil unmount force "$MNT" 2>/dev/null || true
mount -o nobrowse -t apfs "$SYS_VOL" "$MNT"
touch "$MNT/.irisxe_wtest" 2>/dev/null && rm -f "$MNT/.irisxe_wtest" || { echo "!! $MNT not writable"; diskutil unmount "$MNT" 2>/dev/null||true; exit 1; }

BUNDLE="$MNT/$REL"
PLUG="$BUNDLE/libMTLIGCCompilerPlugin.dylib"
REAL="$BUNDLE/irisxe_real"
[ -f "$BUNDLE/libigc.dylib" ] || { echo "!! libigc.dylib missing in bundle — abort"; diskutil unmount "$MNT" 2>/dev/null||true; exit 1; }

echo "== 2. determine Apple's ORIGINAL plugin code (source) =="
# Prefer the .orig we saved on a prior install; else the live plugin IS Apple's (first install).
if [ -f "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib" ]; then
  APPLE_SRC="$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib"
else
  APPLE_SRC="$PLUG"   # first install: the canonical file is still Apple's
  cp -X "$PLUG" "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib"   # keep a backup for rollback
fi
# One-time off-volume backup of Apple's code (only if we don't already have a plausible one).
mkdir -p "$BACKUP_DIR"
[ -f "$BACKUP_DIR/libMTLIGCCompilerPlugin.APPLE-ORIG.dylib" ] || cp -X "$APPLE_SRC" "$BACKUP_DIR/libMTLIGCCompilerPlugin.APPLE-ORIG.dylib" 2>/dev/null || true
echo "   Apple original source: $APPLE_SRC"

echo "== 3. build irisxe_real/ (original under its REAL name + libigc beside it) =="
rm -rf "$REAL"
mkdir -p "$REAL"
cp -X "$APPLE_SRC" "$REAL/libMTLIGCCompilerPlugin.dylib"   # MUST keep this exact filename
ln -s ../libigc.dylib "$REAL/libigc.dylib"
[ -f "$BUNDLE/libISAProfilerDyn.dylib" ] && ln -s ../libISAProfilerDyn.dylib "$REAL/libISAProfilerDyn.dylib" || true
ls -l "$REAL"

echo "== 4. install OUR wrapper (canonical) + libxlat (beside it) =="
cp -X "$SRC/libMTLIGCCompilerPlugin.dylib" "$PLUG"
cp -X "$SRC/libxlat.dylib" "$BUNDLE/libxlat.dylib"

echo "== 5. ad-hoc codesign OUR files only (leave Apple's original + libigc pristine) =="
codesign -f -s - "$PLUG"
codesign -f -s - "$BUNDLE/libxlat.dylib"
find "$BUNDLE" -name '._*' -delete 2>/dev/null || true

echo "== 6. verify =="
ls -l "$PLUG" "$BUNDLE/libxlat.dylib" "$REAL/libMTLIGCCompilerPlugin.dylib"
echo "   wrapper kRealPlugin target exists: $([ -e "$REAL/libMTLIGCCompilerPlugin.dylib" ] && echo yes)"
echo "   libigc reachable from subdir:      $([ -e "$REAL/libigc.dylib" ] && echo yes)"

echo "== 7. bless a new boot snapshot =="
if ! bless --folder "$MNT/System/Library/CoreServices" --bootefi --create-snapshot; then
  echo "!! bless failed — NOT rebooting (old snapshot still boots; change inactive). Investigate."; exit 1
fi

if [ "${NO_REBOOT:-0}" = 1 ]; then
  sync; diskutil unmount "$MNT" >/dev/null 2>&1 || true
  echo "== DONE. Reboot to use the new snapshot. =="; exit 0
fi
echo "== DONE. Rebooting in 6s (Ctrl-C to cancel). =="
sync; sleep 6
reboot
