#!/usr/bin/env python3
"""Iris Xe (Tiger Lake, Gen12) Metal driver installer for macOS Tahoe on OpenCore.

  ./install.sh                          interactive: status, then install, uninstall or run the demos
  ./install.sh status                   what is installed and running now
  ./install.sh build                    fetch the upstream sources into ext/ and build everything into build/
  ./install.sh install [PART] [opts]    build, then install. PART: opencore, plugin or all (default all)
  ./install.sh uninstall [PART] [opts]  undo. PART: opencore, plugin or all (default all)
  ./install.sh test [--full]            run the compute and 3D demos on the Iris Xe

Parts:
  opencore  IrisXeAccel.kext into your OpenCore folder, and in its config.plist: the Kernel>Add entry, IGPU device-id
            0x8A50, the driver's boot-args (with amfi_get_out_of_my_way=1), csr-active-config ff0f0000 (SIP and
            authenticated root off, which the plugin needs) and SecureBootModel Disabled. The macOS volume is untouched.
  plugin    the shader-compiler wrapper on the macOS system volume: every shader compiled for the Intel GPU is
            translated Gen11 -> Gen12. Needs a boot with SIP/authenticated root off (the opencore part, then a
            reboot). Writes a new boot snapshot. A macOS update removes it: run ./install.sh install plugin again.
            Uninstall makes macOS boot Apple's last sealed snapshot again.

Options:
  --oc DIR       the OpenCore folder (the folder holding config.plist and OpenCore.efi). Default: ask, listing every
                 OpenCore folder on the EFI partitions
  --esp DISK     look only on this EFI partition (for example disk0s1)
  --client NAME  which process may use the Intel GPU (boot-arg irisxe-client): irisxemtl (default, the demos only)
                 or all (every app, WindowServer included: expect freezes)
  --no-build     use what is already in build/
  --dry-run      print every change, write nothing (builds still run unless --no-build)
  --yes          do not ask before changing anything
  --force        skip the Tiger Lake / macOS 26 checks and the safety stops

OpenCore changes get a dated config.plist backup next to it (and in build/esp_backups/) and are recorded in
<OpenCore folder>/irisxe-macos-driver.json, which uninstall uses. EFI partitions the installer mounted are unmounted
again before it exits.
"""
import copy
import datetime
import difflib
import json
import os
import platform
import plistlib
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TAG = "[irisxe-macos-driver]"
MANIFEST = "irisxe-macos-driver.json"
NVRAM_GUID = "7C436110-AB2A-4BBB-A880-FE41995C9F82"   # Apple's global NVRAM GUID (boot-args, csr-active-config)
IGPU_PATH = "PciRoot(0x0)/Pci(0x2,0x0)"
SPOOF_ID = bytes.fromhex("508a0000")                  # 0x8A50: Apple's ICL accelerator matches it, the ICL framebuffer not
CSR_VALUE = bytes.fromhex("ff0f0000")                 # 0xFFF, what the T14 test config used
CSR_NEEDED = 0x0002 | 0x0800                          # CSR_ALLOW_UNRESTRICTED_FS | CSR_ALLOW_UNAUTHENTICATED_ROOT
KEXT_NAME = "IrisXeAccel.kext"
KEXT_ID = "org.irisxemetal.IrisXeAccel"
BUNDLE = "/System/Library/Extensions/AppleIntelGraphicsShared.bundle/Contents/MacOS"
TESTED_BUILD = "26.7.1 (25G241)"
TGL_MODELS = {140: "Tiger Lake UP3/UP4", 141: "Tiger Lake H"}
TGL_GPU_IDS = {0x9A40, 0x9A49, 0x9A60, 0x9A68, 0x9A70, 0x9A78, 0x9AC0, 0x9AC9, 0x9AD9, 0x9AF8}

# The boot-args of the last working test boot on the ThinkPad T14 Gen 2i (2026-10-31), minus pure debugging ones
# (irisxe-dumpisa, irisxe-tracetail, irisxe-test) and irisxe-fixps (a no-op with the published psblobs.h stub).
# What each one does: the comment block at the top of tools/irisxe_accel/IrisXeAccel.cpp.
DRIVER_BOOTARGS = ["-allow3d", "-disablegfxfirmware", "-lilubetaall", "amfi_get_out_of_my_way=1",
                   "irisxeaccel=2", "irisxecsb=4", "irisxeaccel-delay=0", "irisxe-headless=1",
                   "irisxe-l3fix=1", "irisxe-urbfix=1", "irisxe-urbscope=0", "irisxe-dsfix=1", "irisxe-depthfix=1",
                   "irisxe-stencilfix=1", "irisxe-ccsfix=1", "irisxe-clearfix=1", "irisxe-hdcfix=1"]

# upstream sources needed for the build: name -> (url, commit, directory, sparse dirs or None)
REFS = {
    "igc": ("https://github.com/intel/intel-graphics-compiler.git", "4d1fff53ee252f32b6738824aa7b268785763bbe",
            "ext/igc", ["IGC/AdaptorOCL/ocl_igc_shared/executable_format", "inc", "visa/iga", "visa/include"]),
    "lilu": ("https://github.com/acidanthera/Lilu.git", "0515f40b7f2a096adc85e832a4c6104fbd07f936", "ext/lilu", None),
}

OUT_KEXT = "build/irisxe_accel/IrisXeAccel.kext"
OUT_PLUGIN = ["build/irisxe_plugin/libMTLIGCCompilerPlugin.dylib", "build/irisxe_plugin/libxlat.dylib"]
OUT_DEMOS = ["build/irisxe_mtltest/irisxemtl", "build/irisxe_rendertest/irisxemtl"]

DRY = False
ONLY_ESP = None
MOUNTED = []


# ---------------------------------------------------------------- helpers

def say(msg=""):
    print(msg, flush=True)


def die(msg, code=1):
    say("STOP: " + msg)
    raise SystemExit(code)


def q(argv):
    return " ".join(shlex.quote(a) for a in argv)


def run(cmd, check=True, capture=False, env=None, cwd=None):
    r = subprocess.run(cmd, check=False, capture_output=capture, text=True, env=env, cwd=cwd)
    if check and r.returncode != 0:
        detail = (r.stderr or r.stdout or "").strip() if capture else ""
        die("%s failed (exit %d)%s" % (q(cmd), r.returncode, (": " + detail[-800:]) if detail else ""))
    return r


def out(cmd):
    return run(cmd, capture=True, check=False).stdout.strip()


def sudo_prefix(path):
    p = path
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return [] if os.access(p, os.W_OK) else ["sudo"]


def do(cmd, path_for_sudo=None):
    full = (sudo_prefix(path_for_sudo) if path_for_sudo else []) + cmd
    if DRY:
        say("  would run: " + q(full))
        return
    run(full)


def ask(prompt, default=""):
    try:
        a = input(prompt).strip()
    except EOFError:
        a = ""
    return a or default


def confirm(prompt, assume_yes):
    if assume_yes or DRY:
        return True
    return ask(prompt + " Type yes to go on: ").lower() == "yes"


def now_tag():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def rel(p):
    return os.path.relpath(p, ROOT) if p.startswith(ROOT + "/") else p


# ---------------------------------------------------------------- this Mac

def le32(v):
    return int.from_bytes(v[:4], "little") if isinstance(v, bytes) and len(v) >= 2 else None


def bootargs_now():
    return out(["sysctl", "-n", "kern.bootargs"]).split()


def macos_version():
    return out(["sw_vers", "-productVersion"]), out(["sw_vers", "-buildVersion"])


def cpu():
    fam = out(["sysctl", "-n", "machdep.cpu.family"])
    model = out(["sysctl", "-n", "machdep.cpu.model"])
    return (int(fam) if fam.isdigit() else -1, int(model) if model.isdigit() else -1,
            out(["sysctl", "-n", "machdep.cpu.brand_string"]))


def intel_gpu():
    """The Intel display device (IOPCIDevice, vendor 8086, class 03xxxx): its properties, or None."""
    text = out(["ioreg", "-a", "-r", "-c", "IOPCIDevice", "-d", "1"])
    try:
        devs = plistlib.loads(text.encode()) if text else []
    except Exception:
        return None
    for d in devs if isinstance(devs, list) else [devs]:
        if le32(d.get("vendor-id")) == 0x8086 and (le32(d.get("class-code")) or 0) >> 16 == 0x03:
            return d
    return None


def kext_loaded():
    return KEXT_ID in out(["kextstat", "-l", "-b", KEXT_ID])


def auth_root_disabled():
    return "disabled" in out(["csrutil", "authenticated-root", "status"]).lower()


def plugin_installed():
    return os.path.isfile(os.path.join(BUNDLE, "irisxe_real", "libMTLIGCCompilerPlugin.dylib"))


def machine_problems():
    """Reasons this Mac is not what the driver was made for (empty = fine)."""
    probs = []
    if platform.machine() != "x86_64":
        probs.append("this is not an Intel Mac/PC (%s)" % platform.machine())
    ver, build = macos_version()
    if ver.split(".")[0] != "26":
        probs.append("macOS %s: the driver hooks Apple's macOS 26 (Tahoe) graphics kexts only" % ver)
    fam, model, brand = cpu()
    if fam != 6 or model not in TGL_MODELS:
        probs.append("the CPU is not Tiger Lake (11th gen Core, Iris Xe): %s, family %d model %d" % (brand, fam, model))
    return probs


def check_machine(args):
    probs = machine_problems()
    if probs and not args.force:
        die("; ".join(probs) + ". (--force skips this check)")
    for p in probs:
        say("WARNING (--force): " + p)
    ver, build = macos_version()
    if "%s (%s)" % (ver, build) != TESTED_BUILD:
        say("note: tested on macOS %s only, this is %s (%s). If Apple's code changed, IrisXeAccel refuses to start "
            "(it checks the bytes it patches) instead of patching blind." % (TESTED_BUILD, ver, build))
    g = intel_gpu()
    gid = le32(g.get("device-id")) if g else None
    if gid is not None and gid not in TGL_GPU_IDS | {0x8A50}:
        say("WARNING: the Intel GPU reports device-id 0x%04X, not a Tiger Lake Iris Xe id" % gid)
    elif gid is not None and gid != 0x9A49 and gid != 0x8A50:
        say("note: only the 80/96 EU Iris Xe (0x9A49) was tested; this one is 0x%04X" % gid)


# ---------------------------------------------------------------- EFI partitions and OpenCore folders

def diskutil_plist(verb, *rest):
    r = run(["diskutil", verb, "-plist"] + list(rest), capture=True, check=False)
    try:
        return plistlib.loads(r.stdout.encode())
    except Exception:
        return {}


def efi_partitions():
    if ONLY_ESP:
        if diskutil_plist("info", ONLY_ESP).get("Content") != "EFI":
            die("%s is not an EFI partition" % ONLY_ESP)
        yield ONLY_ESP
        return
    for disk in diskutil_plist("list").get("AllDisksAndPartitions", []):
        for p in disk.get("Partitions", []):
            if p.get("Content") == "EFI":
                yield p["DeviceIdentifier"]


def mount_point(part):
    return diskutil_plist("info", part).get("MountPoint") or ""


def mount(part, write):
    mp = mount_point(part)
    if mp and (not write or diskutil_plist("info", part).get("WritableVolume")):
        return mp
    if mp and part in MOUNTED:
        run(["sudo", "diskutil", "unmount", part], capture=True)
    elif mp:
        die("%s is mounted read-only by someone else; unmount it first" % part)
    say("mounting EFI partition %s (sudo may ask for your password)" % part)
    run(["sudo", "diskutil", "mount"] + ([] if write else ["readOnly"]) + [part], capture=True)
    if part not in MOUNTED:
        MOUNTED.append(part)
    return mount_point(part)


def unmount_ours():
    for part in reversed(MOUNTED):
        subprocess.run(["sync"])
        r = subprocess.run(["sudo", "diskutil", "unmount", part], capture_output=True, text=True)
        say("unmounted %s" % part if r.returncode == 0 else "WARNING: could not unmount %s: %s" % (part, r.stderr.strip()))
    MOUNTED.clear()


def oc_folders_in(efi_dir):
    found = []
    if os.path.isdir(efi_dir):
        for n in sorted(os.listdir(efi_dir)):
            d = os.path.join(efi_dir, n)
            if os.path.isfile(os.path.join(d, "config.plist")) and os.path.isfile(os.path.join(d, "OpenCore.efi")):
                found.append(d)
    return found


def choose_oc(args):
    """(EFI partition or None, OpenCore folder), mounted read-only; writable() remounts it for writing."""
    if args.oc:
        oc = os.path.abspath(os.path.expanduser(args.oc))
        if not os.path.isfile(os.path.join(oc, "config.plist")):
            die("no config.plist in %s" % oc)
        return None, oc
    found = []
    for part in efi_partitions():
        mp = mount(part, False)
        if mp:
            found += [(part, d) for d in oc_folders_in(os.path.join(mp, "EFI"))]
    if not found:
        die("no OpenCore folder (EFI/<name>/config.plist + OpenCore.efi) on any EFI partition; use --oc DIR")
    if len(found) == 1 and args.yes:
        part, d = found[0]
    else:
        say("OpenCore folders on this Mac:")
        for i, (p, d) in enumerate(found, 1):
            say("  %d) %s   (%s)%s" % (i, d, p, "   [driver installed]" if os.path.isfile(os.path.join(d, MANIFEST))
                                       else ""))
        a = ask("Which one? [1]: ", "1")
        try:
            part, d = found[int(a) - 1]
        except (ValueError, IndexError):
            die("no such choice: %s" % a)
    return part, d


def writable(part, d):
    if part is None or DRY:
        return d
    relpath = os.path.relpath(d, mount_point(part))
    return os.path.join(mount(part, True), relpath)


# ---------------------------------------------------------------- config.plist editing (in memory)

def load_config(oc):
    with open(os.path.join(oc, "config.plist"), "rb") as f:
        return plistlib.load(f)


def kernel_add(cfg):
    return cfg.setdefault("Kernel", {}).setdefault("Add", [])


def find_entry(lst, key, value):
    for i, e in enumerate(lst):
        if isinstance(e, dict) and e.get(key) == value:
            return i
    return None


def enabled_kext(cfg, name):
    i = find_entry(kernel_add(cfg), "BundlePath", name)
    return i is not None and kernel_add(cfg)[i].get("Enabled", False)


def nvram_add(cfg):
    return cfg.setdefault("NVRAM", {}).setdefault("Add", {}).setdefault(NVRAM_GUID, {})


def boot_args(cfg):
    return nvram_add(cfg).get("boot-args", "")


def add_bootargs(cfg, wanted, notes):
    """Add each boot-arg (replacing another value of the same key); returns the ones added, for uninstall."""
    args = boot_args(cfg).split()
    added = []
    for w in wanted:
        key = w.split("=")[0]
        if w in args:
            continue
        old = [a for a in args if a.split("=")[0] == key]
        args = [a for a in args if a.split("=")[0] != key] + [w]
        added.append({"arg": w, "replaced": old})
        notes.append("boot-arg %s%s" % (w, (" (replaces %s)" % " ".join(old)) if old else ""))
    nvram_add(cfg)["boot-args"] = " ".join(args)
    return added


def remove_bootargs(cfg, added, notes):
    args = boot_args(cfg).split()
    for a in added:
        if a["arg"] in args:
            args.remove(a["arg"])
            args += [o for o in a.get("replaced", []) if o not in args]
            notes.append("removed boot-arg %s%s" % (a["arg"], (", put back " + " ".join(a["replaced"]))
                                                    if a.get("replaced") else ""))
    nvram_add(cfg)["boot-args"] = " ".join(args)


def plist_xml(cfg):
    return plistlib.dumps(cfg, fmt=plistlib.FMT_XML, sort_keys=False).decode("utf-8", "replace").splitlines()


def write_config(oc, old, new):
    c = os.path.join(oc, "config.plist")
    diff = list(difflib.unified_diff(plist_xml(old), plist_xml(new), "config.plist (now)", "config.plist (new)",
                                     n=2, lineterm=""))
    if not diff:
        say("  config.plist: no change")
        return
    if DRY:
        say("  config.plist changes:")
        for line in diff[2:]:
            say("    " + line)
        return
    backup = "config.before-irisxe-installer-%s.plist" % now_tag()
    do(["cp", "-X", c, os.path.join(oc, backup)], oc)
    os.makedirs(os.path.join(ROOT, "build", "esp_backups"), exist_ok=True)
    shutil.copyfile(c, os.path.join(ROOT, "build", "esp_backups", "%s-%s" % (os.path.basename(oc), backup)))
    say("  backup: %s (+ build/esp_backups/)" % os.path.join(oc, backup))
    fd, tmp = tempfile.mkstemp(suffix=".plist")
    with os.fdopen(fd, "wb") as f:
        plistlib.dump(new, f, sort_keys=False)
    run(["plutil", "-lint", "-s", tmp])
    do(["cp", "-X", tmp, c], oc)
    os.unlink(tmp)
    run(["plutil", "-lint", "-s", c])
    say("  config.plist written (%d lines changed)" % sum(1 for l in diff[2:] if l[:1] in "+-"))


def load_manifest(oc):
    p = os.path.join(oc, MANIFEST)
    if os.path.isfile(p):
        with open(p) as f:
            return json.load(f)
    return {"version": 1}


def save_manifest(oc, m):
    if DRY:
        return
    p = os.path.join(oc, MANIFEST)
    if not m.get("opencore"):
        if os.path.exists(p):
            do(["rm", "-f", p], oc)
        return
    fd, tmp = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(m, f, indent=1, sort_keys=True)
    do(["cp", "-X", tmp, p], oc)
    os.unlink(tmp)


def copy_kext(src, oc):
    dst_dir = os.path.join(oc, "Kexts")
    dst = os.path.join(dst_dir, os.path.basename(src))
    if DRY:
        say("  would copy %s -> %s" % (rel(src), dst))
        return
    do(["rm", "-rf", dst], oc)
    do(["cp", "-R", "-X", src, dst], oc)
    do(["find", dst, "-name", "._*", "-type", "f", "-delete"], oc)
    ex = "Contents/MacOS/IrisXeAccel"
    run(["cmp", "-s", os.path.join(src, ex), os.path.join(dst, ex)])
    say("  copied %s -> %s" % (rel(src), dst))


# ---------------------------------------------------------------- upstream sources and build

def fetch_ref(name):
    url, commit, d, sparse = REFS[name]
    path = os.path.join(ROOT, d)
    if os.path.isdir(os.path.join(path, ".git")):
        say("  %s: already in %s" % (name, d))
        return
    say("  %s: %s %s -> %s%s" % (name, url, commit[:10], d, " (sparse)" if sparse else ""))
    if DRY:
        return
    if os.path.isdir(path):
        shutil.rmtree(path)
    run(["git", "init", "-q", path])
    run(["git", "-C", path, "remote", "add", "origin", url])
    if sparse:
        run(["git", "-C", path, "sparse-checkout", "set", "--cone"] + sparse)
    run(["git", "-C", path, "fetch", "-q", "--depth", "1"] + (["--filter=blob:none"] if sparse else []) +
        ["origin", commit])
    run(["git", "-C", path, "checkout", "-q", "FETCH_HEAD"])


def apply_iga_patches():
    igc = os.path.join(ROOT, "ext/igc")
    pdir = os.path.join(ROOT, "patches/iga")
    for p in sorted(f for f in os.listdir(pdir) if f.endswith(".patch")):
        pp = os.path.join(pdir, p)
        if run(["git", "-C", igc, "apply", "--check", "--reverse", pp], capture=True, check=False).returncode == 0:
            say("  patch %s: already applied" % p)
            continue
        if DRY:
            say("  would apply patch %s" % p)
            continue
        run(["git", "-C", igc, "apply", pp], capture=True)
        say("  patch %s: applied" % p)


def cmake_ninja():
    """cmake and ninja paths: from PATH, else from build/.venv (pip), else install them there."""
    venv = os.path.join(ROOT, "build", ".venv", "bin")
    found = {}
    for tool in ("cmake", "ninja"):
        found[tool] = shutil.which(tool) or (os.path.join(venv, tool) if os.access(os.path.join(venv, tool), os.X_OK)
                                             else None)
    if all(found.values()):
        return found["cmake"], found["ninja"]
    say("  cmake/ninja not found: installing both into build/.venv with pip (downloads about 30 MB from PyPI)")
    if DRY:
        return "cmake", "ninja"
    run(["/usr/bin/python3", "-m", "venv", os.path.dirname(venv)])
    run([os.path.join(venv, "pip"), "install", "-q", "--disable-pip-version-check", "cmake>=3.20", "ninja"],
        capture=True)
    return os.path.join(venv, "cmake"), os.path.join(venv, "ninja")


def build_step(name, argv, env):
    log = os.path.join(ROOT, "build", "logs", name + ".log")
    shown = q([rel(a) for a in argv])
    if DRY:
        say("  would run: " + shown)
        return
    say("  %-10s %s" % (name, shown))
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run(argv, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        with open(log) as f:
            tail = f.read()[-2000:]
        die("build step %s failed (log: %s):\n%s" % (name, rel(log), tail))


def cmd_build(args, lilu_kext=None):
    if " " in ROOT:
        die("the repository path has a space in it (%s); the build scripts need a path without spaces" % ROOT)
    for tool, hint in (("git", "xcode-select --install"), ("clang", "xcode-select --install")):
        if not shutil.which(tool):
            die("%s not found: install Apple's Command Line Tools (%s)" % (tool, hint))
    if run(["xcrun", "--show-sdk-path"], capture=True, check=False).returncode != 0:
        die("no macOS SDK: install Apple's Command Line Tools (xcode-select --install)")
    say("== upstream sources (ext/)")
    for name in REFS:
        fetch_ref(name)
    if os.path.isdir(os.path.join(ROOT, "ext/igc")):
        apply_iga_patches()
    say("== build (logs in build/logs/)")
    cmake, ninja = cmake_ninja()
    env = dict(os.environ, CMAKE=cmake, NINJA=ninja, LILUKEXT=lilu_kext or "")
    sh = lambda s: ["/bin/sh", os.path.join(ROOT, s)]
    build_step("iga", sh("tools/xlat/build_iga.sh"), env)
    build_step("xlat", sh("tools/xlat/build.sh"), env)
    build_step("plugin", sh("tools/irisxe_plugin/build.sh"), env)
    build_step("kext", ["/bin/bash", os.path.join(ROOT, "tools/irisxe_accel/build.sh")], env)
    build_step("compute", sh("tools/irisxe_mtltest/build.sh"), env)
    build_step("render", sh("tools/irisxe_rendertest/build.sh"), env)
    if not DRY:
        missing_outputs(OUT_PLUGIN + OUT_DEMOS + [OUT_KEXT], stop=True)
        say("build OK: %s, %s, %s" % (OUT_KEXT, ", ".join(OUT_PLUGIN), ", ".join(OUT_DEMOS)))
        if not lilu_kext:
            say("note: the kext's Lilu imports were checked against no Lilu.kext (install checks them against "
                "the Lilu.kext in your OpenCore folder)")


def missing_outputs(paths, stop):
    missing = [p for p in paths if not os.path.exists(os.path.join(ROOT, p))]
    if missing and stop:
        die("not built: %s (run ./install.sh build, or leave out --no-build)" % ", ".join(missing))
    return missing


# ---------------------------------------------------------------- status

def cmd_status(args):
    ver, build = macos_version()
    fam, model, brand = cpu()
    say("Iris Xe Metal driver: status")
    say("  macOS        %s (%s)%s" % (ver, build, "" if "%s (%s)" % (ver, build) == TESTED_BUILD
                                       else "   (tested: %s)" % TESTED_BUILD))
    say("  CPU          %s (%s)" % (brand, TGL_MODELS.get(model, "not Tiger Lake") if fam == 6 else "not Tiger Lake"))
    g = intel_gpu()
    if g:
        gid = le32(g.get("device-id"))
        say("  Intel GPU    8086:%04x%s" % (gid or 0, "  (= the driver's device-id spoof)" if gid == 0x8A50 else ""))
    else:
        say("  Intel GPU    not found in the I/O registry")
    st = g.get("IrisXeAccel") if g else None
    say("  IrisXeAccel  %s" % ("loaded" if kext_loaded() else "not loaded"))
    if isinstance(st, dict):
        items = [(k, v) for k, v in st.items() if not isinstance(v, (dict, list, bytes))]
        for k, v in items[:10]:
            say("    %-18s %s" % (k, v))
    ba = bootargs_now()
    active = [a for a in DRIVER_BOOTARGS if a in ba]
    client = next((a for a in ba if a.startswith("irisxe-client=")), None)
    say("  boot-args    %d of the driver's %d active%s%s" % (
        len(active), len(DRIVER_BOOTARGS),
        (", missing: " + " ".join(a for a in DRIVER_BOOTARGS if a not in ba)) if 4 <= len(active) < len(DRIVER_BOOTARGS)
        else "", (", " + client) if client else ""))
    say("  SIP          %s; authenticated root %s" % (
        out(["csrutil", "status"]).replace("System Integrity Protection status: ", "").split("\n")[0].rstrip("."),
        "disabled" if auth_root_disabled() else "enabled"))
    say("  plugin       %s" % ("installed on the booted system volume" if plugin_installed() else "not installed"))
    for part in efi_partitions():
        mp = mount_point(part)
        for d in oc_folders_in(os.path.join(mp, "EFI")) if mp else []:
            say("  OpenCore     %s: %s" % (d, "driver installed" if os.path.isfile(os.path.join(d, MANIFEST))
                                           else "driver not installed"))
    probs = machine_problems()
    if probs:
        say("  NOTE         " + "; ".join(probs))


# ---------------------------------------------------------------- install / uninstall

def plan_opencore(cfg, rec, args, notes):
    """Change cfg in memory; record in rec what uninstall needs."""
    lst = kernel_add(cfg)
    i = find_entry(lst, "BundlePath", KEXT_NAME)
    if i is None:
        entry = {"Arch": "x86_64", "BundlePath": KEXT_NAME, "Comment": "Iris Xe Metal (Lilu plugin) " + TAG,
                 "Enabled": True, "ExecutablePath": "Contents/MacOS/IrisXeAccel", "MaxKernel": "",
                 "MinKernel": "", "PlistPath": "Contents/Info.plist"}
        lst.append(entry)                     # after Lilu (cmd_install checked it is listed)
        rec["kext_entry_added"] = True
        notes.append("Kernel>Add: %s" % KEXT_NAME)
    elif not lst[i].get("Enabled", False):
        lst[i]["Enabled"] = True
        rec.setdefault("kext_entry_enabled", True)
        notes.append("Kernel>Add: enabled the existing %s entry" % KEXT_NAME)
    dp = cfg.setdefault("DeviceProperties", {}).setdefault("Add", {})
    ig = dp.setdefault(IGPU_PATH, {})
    if ig.get("device-id") != SPOOF_ID:
        if "devid_prev" not in rec:
            rec["devid_prev"] = ig["device-id"].hex() if isinstance(ig.get("device-id"), bytes) else None
        ig["device-id"] = SPOOF_ID
        notes.append("DeviceProperties %s device-id = 508A0000 (0x8A50)" % IGPU_PATH)
    wanted = DRIVER_BOOTARGS + ["irisxe-client=%s" % args.client]
    added = add_bootargs(cfg, wanted, notes)
    prev = {a["arg"].split("=")[0]: a for a in rec.get("bootargs", [])}
    for a in added:
        key = a["arg"].split("=")[0]
        if key in prev:                       # re-install: keep the value from before the first install
            a["replaced"] = prev[key]["replaced"]
        prev[key] = a
    rec["bootargs"] = list(prev.values())
    nv = nvram_add(cfg)
    cur = nv.get("csr-active-config")
    if (le32(cur) or 0) & CSR_NEEDED != CSR_NEEDED:
        if "csr_prev" not in rec:
            rec["csr_prev"] = cur.hex() if isinstance(cur, bytes) else None
        nv["csr-active-config"] = CSR_VALUE
        notes.append("csr-active-config = FF0F0000 (SIP and authenticated root off)")
    dl = cfg["NVRAM"].setdefault("Delete", {}).setdefault(NVRAM_GUID, [])
    for k in ("boot-args", "csr-active-config"):
        if k not in dl:
            dl.append(k)
            notes.append("NVRAM>Delete: %s (so the new value replaces the one stored in NVRAM)" % k)
    sec = cfg.setdefault("Misc", {}).setdefault("Security", {})
    if sec.get("SecureBootModel") != "Disabled":
        if "sbm_prev" not in rec:
            rec["sbm_prev"] = sec.get("SecureBootModel")
        sec["SecureBootModel"] = "Disabled"
        notes.append("SecureBootModel = Disabled (Apple Secure Boot refuses a modified system snapshot)")


def config_warnings(cfg):
    w = []
    if not cfg.get("Kernel", {}).get("Quirks", {}).get("DisableLinkeditJettison", False):
        w.append("Kernel>Quirks>DisableLinkeditJettison is off; Lilu plugins need it on")
    ba = boot_args(cfg).split()
    if "-wegnoigpu" in ba:
        w.append("boot-arg -wegnoigpu hides the Intel GPU from macOS; the driver cannot work with it")
    ig = cfg.get("DeviceProperties", {}).get("Add", {}).get(IGPU_PATH, {})
    extra = sorted(k for k in ig if k != "device-id")
    if extra:
        w.append("%s also sets %s; the tested config had only device-id there. If the screen stays black, "
                 "remove them" % (IGPU_PATH, ", ".join(extra)))
    return w


def opencore_install(args, oc):
    cfg = load_config(oc)
    old = copy.deepcopy(cfg)
    m = load_manifest(oc)
    rec = m.get("opencore") or {}
    notes = []
    plan_opencore(cfg, rec, args, notes)
    say("== OpenCore: %s" % oc)
    say("  kext: %s -> Kexts/" % OUT_KEXT)
    for n in notes:
        say("  config: " + n)
    for w in config_warnings(cfg):
        say("  WARNING: " + w)
    copy_kext(os.path.join(ROOT, OUT_KEXT), oc)
    write_config(oc, old, cfg)
    rec["installed"] = rec.get("installed") or now_tag()
    rec["updated"] = now_tag()
    m["opencore"] = rec
    save_manifest(oc, m)


def opencore_uninstall(args, oc):
    m = load_manifest(oc)
    rec = m.get("opencore")
    if not rec:
        say("== OpenCore: %s: the installer has no record of installing here (no %s); nothing to undo" % (oc, MANIFEST))
        return
    cfg = load_config(oc)
    old = copy.deepcopy(cfg)
    notes = []
    lst = kernel_add(cfg)
    i = find_entry(lst, "BundlePath", KEXT_NAME)
    if i is not None and rec.get("kext_entry_added"):
        del lst[i]
        notes.append("Kernel>Add: removed %s" % KEXT_NAME)
    elif i is not None and rec.get("kext_entry_enabled"):
        lst[i]["Enabled"] = False
        notes.append("Kernel>Add: disabled %s again" % KEXT_NAME)
    if "devid_prev" in rec:
        dp = cfg.setdefault("DeviceProperties", {}).setdefault("Add", {})
        ig = dp.setdefault(IGPU_PATH, {})
        if rec["devid_prev"] is None:
            ig.pop("device-id", None)
            if not ig:
                del dp[IGPU_PATH]
            notes.append("DeviceProperties: removed the device-id spoof")
        else:
            ig["device-id"] = bytes.fromhex(rec["devid_prev"])
            notes.append("DeviceProperties: device-id back to %s" % rec["devid_prev"].upper())
    remove_bootargs(cfg, rec.get("bootargs", []), notes)
    nv = nvram_add(cfg)
    if "csr_prev" in rec:
        if rec["csr_prev"] is None:
            nv.pop("csr-active-config", None)
            notes.append("csr-active-config removed again")
        else:
            nv["csr-active-config"] = bytes.fromhex(rec["csr_prev"])
            notes.append("csr-active-config back to %s" % rec["csr_prev"].upper())
    if "sbm_prev" in rec:
        sec = cfg.setdefault("Misc", {}).setdefault("Security", {})
        if rec["sbm_prev"] is None:
            sec.pop("SecureBootModel", None)
        else:
            sec["SecureBootModel"] = rec["sbm_prev"]
        notes.append("SecureBootModel back to %s" % rec["sbm_prev"])
    say("== OpenCore: %s" % oc)
    for n in notes:
        say("  config: " + n)
    say("  (NVRAM>Delete keeps boot-args/csr-active-config, so the restored values replace ours at the next boot)")
    write_config(oc, old, cfg)
    kdir = os.path.join(oc, "Kexts", KEXT_NAME)
    if os.path.isdir(kdir) and find_entry(kernel_add(cfg), "BundlePath", KEXT_NAME) is None:
        do(["rm", "-rf", kdir], oc)
        say("  removed Kexts/%s" % KEXT_NAME)
    m.pop("opencore", None)
    save_manifest(oc, m)


def sudo_script(script, env):
    argv = ["sudo", "env"] + ["%s=%s" % kv for kv in sorted(env.items())] + ["/bin/sh", os.path.join(ROOT, script)]
    if DRY:
        say("  would run: " + q([rel(a) for a in argv]))
        return
    say("  running: %s (sudo may ask for your password)" % script)
    r = subprocess.run(argv, cwd=ROOT)
    if r.returncode != 0:
        die("%s failed (exit %d); see its output above" % (script, r.returncode))


def plugin_install(args):
    say("== shader-compiler plugin (macOS system volume: %s)" % BUNDLE)
    if not auth_root_disabled():
        if DRY:
            say("  (authenticated root is enabled now: a real run stops here until a reboot with the opencore part)")
        else:
            die("authenticated root is still enabled, so the system volume cannot be changed. Boot once with the "
                "opencore part installed (it sets csr-active-config), then run: ./install.sh install plugin")
    if "amfi_get_out_of_my_way=1" not in bootargs_now():
        say("  note: amfi_get_out_of_my_way=1 is not active in this boot. Without it macOS refuses the ad-hoc signed "
            "plugin: the opencore part sets it for the next boot.")
    say("  wraps Apple's libMTLIGCCompilerPlugin.dylib (kept in irisxe_real/, a copy in build/plugin_backup/), "
        "adds libxlat.dylib, blesses a new boot snapshot")
    sudo_script("tools/irisxe_plugin/do-install.sh",
                {"IRISXE_PLUGIN_SRC": os.path.join(ROOT, "build/irisxe_plugin"),
                 "IRISXE_BACKUP_DIR": os.path.join(ROOT, "build/plugin_backup"), "NO_REBOOT": "1"})


def plugin_uninstall(args):
    say("== shader-compiler plugin")
    if not plugin_installed() and not args.force:
        say("  not on the booted system volume, nothing to undo. (Installed it without rebooting since? Then run "
            "./install.sh uninstall plugin --force)")
        return False
    if not auth_root_disabled():
        die("authenticated root is enabled, so the system volume cannot be changed (the plugin cannot be on it then)")
    say("  makes macOS boot Apple's last sealed snapshot again (this also drops any other system-volume patch; "
        "tools/irisxe_plugin/rollback.sh restores only this driver's files instead)")
    sudo_script("tools/irisxe_plugin/revert-sealed.sh", {})
    return True


def parts_of(pos):
    names = pos or ["all"]
    res = []
    for n in names:
        if n == "all":
            res += ["opencore", "plugin"]
        elif n in ("opencore", "plugin"):
            res.append(n)
        else:
            die("unknown part %s (opencore, plugin or all)" % n)
    return [p for p in ("opencore", "plugin") if p in res]


def cmd_install(args, parts):
    check_machine(args)
    part = oc = None
    if "opencore" in parts:
        part, oc = choose_oc(args)
        cfg = load_config(oc)
        if not enabled_kext(cfg, "Lilu.kext"):
            die("Lilu.kext is not enabled in %s/config.plist. IrisXeAccel is a Lilu plugin: add Lilu "
                "(github.com/acidanthera/Lilu) first" % oc)
    lilu_bin = os.path.join(oc, "Kexts", "Lilu.kext", "Contents", "MacOS", "Lilu") if oc else None
    if args.no_build:
        need = ([OUT_KEXT] if "opencore" in parts else []) + (OUT_PLUGIN if "plugin" in parts else []) + OUT_DEMOS
        missing_outputs(need, stop=not DRY)
    else:
        cmd_build(args, lilu_bin if lilu_bin and os.path.isfile(lilu_bin) else None)
    say()
    say("About to install: %s%s" % (" + ".join(parts), "   (dry run: nothing is written)" if DRY else ""))
    if "plugin" in parts:
        say("  The plugin changes the macOS system volume. If macOS then fails to boot: start macOS Recovery, open "
            "Terminal and run  bless --mount \"/Volumes/<your macOS volume>\" --bootefi --last-sealed-snapshot")
    if not confirm("Install?", args.yes):
        die("nothing changed")
    if oc:
        opencore_install(args, writable(part, oc))
    deferred = False
    if "plugin" in parts:
        if "opencore" in parts and not auth_root_disabled() and not DRY:
            deferred = True
        else:
            plugin_install(args)
    say()
    if deferred:
        say("DONE with the OpenCore part. Reboot now. SIP and authenticated root are off after the reboot; then run\n"
            "  ./install.sh install plugin\n"
            "and reboot once more. After that: ./install.sh test")
    elif not DRY:
        say("DONE. Reboot, then run ./install.sh status and ./install.sh test")


def cmd_uninstall(args, parts):
    if "opencore" in parts and "plugin" not in parts and plugin_installed() and not args.force:
        die("the shader plugin is still on the system volume. Remove it first (./install.sh uninstall plugin, or "
            "./install.sh uninstall all): turning authenticated root back on over a modified system volume can "
            "leave macOS unable to boot")
    part, oc = choose_oc(args) if "opencore" in parts else (None, None)
    say("About to uninstall: %s%s" % (" + ".join(parts), "   (dry run: nothing is written)" if DRY else ""))
    if not confirm("Uninstall?", args.yes):
        die("nothing changed")
    if "plugin" in parts:
        plugin_uninstall(args)
    if oc:
        opencore_uninstall(args, writable(part, oc))
    if not DRY:
        say("DONE. Reboot to finish.")


def cmd_test(args, pos):
    missing_outputs(OUT_DEMOS, stop=True)
    if not kext_loaded() and not args.force:
        die("IrisXeAccel is not loaded in this boot (./install.sh status). Install the opencore part and reboot first")
    if not plugin_installed():
        say("note: the shader plugin is not installed, so the GPU gets Gen11 code it cannot run: expect FAIL")
    tests = [("compute", [os.path.join(ROOT, OUT_DEMOS[0])]),
             ("3D triangle", [os.path.join(ROOT, OUT_DEMOS[1])])]
    if "--full" in pos or args.full:
        tests.append(("3D full (depth, texture, 3 frames)", [os.path.join(ROOT, OUT_DEMOS[1]), "--full"]))
    say("Running the demos on the Iris Xe. A GPU hang can freeze the whole machine: save your work first.")
    if not confirm("Run them?", args.yes):
        die("nothing run")
    results = []
    for name, argv in tests:
        say("== %s: %s" % (name, q([rel(a) for a in argv])))
        try:
            r = subprocess.run(argv, cwd=ROOT, timeout=120)
            results.append((name, "PASS" if r.returncode == 0 else "FAIL (exit %d)" % r.returncode))
        except subprocess.TimeoutExpired:
            results.append((name, "TIMEOUT (120 s)"))
    say()
    for name, res in results:
        say("  %-38s %s" % (name, res))


def interactive(args):
    cmd_status(args)
    say()
    say("What now?\n  1) install (OpenCore part, then the shader plugin)\n  2) uninstall\n  3) run the demos\n"
        "  4) build only\n  q) quit")
    a = ask("> ", "q").lower()
    if a == "1":
        return cmd_install(args, parts_of([]))
    if a == "2":
        return cmd_uninstall(args, parts_of([]))
    if a == "3":
        return cmd_test(args, [])
    if a == "4":
        return cmd_build(args)
    return None


class Args:
    pass


def parse(argv):
    a = Args()
    a.oc = a.esp = None
    a.client = "irisxemtl"
    a.no_build = a.dry_run = a.yes = a.force = a.full = False
    valued = {"--oc": "oc", "--esp": "esp", "--client": "client"}
    pos = []
    it = iter(argv)
    for x in it:
        if x in valued:
            setattr(a, valued[x], next(it, None) or die("%s needs a value" % x))
        elif "=" in x and x.split("=")[0] in valued:
            setattr(a, valued[x.split("=")[0]], x.split("=", 1)[1])
        elif x in ("-h", "--help", "help"):
            say(__doc__)
            raise SystemExit(0)
        elif x.startswith("--"):
            k = x[2:].replace("-", "_")
            if not hasattr(a, k) or k in valued.values():
                die("unknown option %s (./install.sh --help)" % x)
            setattr(a, k, True)
        else:
            pos.append(x)
    if not a.client or any(c.isspace() for c in a.client):
        die("--client needs one process name (or all)")
    return a, pos


def on_sigterm(_sig, _frame):
    raise SystemExit(143)


def main(argv):
    global DRY, ONLY_ESP
    args, pos = parse(argv)
    DRY = args.dry_run
    ONLY_ESP = args.esp.replace("/dev/", "") if args.esp else None
    signal.signal(signal.SIGTERM, on_sigterm)
    if sys.platform != "darwin":
        die("this installer runs on macOS")
    try:
        if not pos:
            interactive(args)
        elif pos[0] == "status":
            cmd_status(args)
        elif pos[0] == "build":
            cmd_build(args)
        elif pos[0] == "install":
            cmd_install(args, parts_of(pos[1:]))
        elif pos[0] == "uninstall":
            cmd_uninstall(args, parts_of(pos[1:]))
        elif pos[0] == "test":
            cmd_test(args, pos[1:])
        else:
            die("unknown command %s (./install.sh --help)" % pos[0])
    except KeyboardInterrupt:
        say("\ninterrupted")
        raise SystemExit(130)
    finally:
        unmount_ours()


if __name__ == "__main__":
    main(sys.argv[1:])
