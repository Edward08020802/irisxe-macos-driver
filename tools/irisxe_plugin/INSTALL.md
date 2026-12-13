# Installing the IrisXe compiler plugin (milestone 8)

This replaces Apple's Intel Metal shader backend (`libMTLIGCCompilerPlugin.dylib`) with our wrapper, so EVERY shader
the system compiles **for the Intel GPU** is translated Gen11->Gen12 at the source (correct size + placement) instead
of our fragile per-process memory patch. On the test boot this affects only shaders compiled for the Intel GPU (our
gated test apps). It makes the 3D triangle work (its VS/PS + internal clear shaders all get translated); general
compute (CS) is now also implemented (rewriteCompute in plugin.cpp) — code-complete, pending one on-device test;
its Intel `cks` checksum is left stale, so if the driver validates it the compile fails cleanly and compute falls
back to the per-process --xlat tool (see the Scope / TODO section + plugin.cpp:160 note).

**This edits the real macOS system volume (shared by both the normal and test boots), not the USB stick.** It is
fully reversible (step 7). Do it with care. Everything here is the USER's to run (SIP/sealed-volume changes).

## Files (already built, x86_64)
- build/irisxe_plugin/libMTLIGCCompilerPlugin.dylib  (the wrapper; install AT Apple's path)
- build/irisxe_plugin/libxlat.dylib                  (the translator; install NEXT TO the wrapper)
The wrapper dlopen's Apple's ORIGINAL from `.../libMTLIGCCompilerPlugin.orig.dylib` (kRealPlugin in plugin.cpp) and
`libxlat.dylib` from its own directory. It aborts rather than recurse if it is ever pointed at itself.

## 0. Prerequisites (USER)
- Disable SIP and sealed-root authentication (from recoveryOS `csrutil`): `csrutil disable` and
  `csrutil authenticated-root disable`. (Hackintosh: also ensure amfi isn't blocking unsigned dylibs — boot-arg
  `amfi_get_out_of_my_way=1` on the TEST OpenCore if load fails with a codesign error.)
- Reboot back to macOS.
- **Back up the whole thing first** — a Time Machine snapshot or at least the bundle (step 2 saves the one file).

## 1. Paths
    BUNDLE=/System/Library/Extensions/AppleIntelGraphicsShared.bundle/Contents/MacOS
    PLUG=$BUNDLE/libMTLIGCCompilerPlugin.dylib

## 2. Mount the system volume writable and back up Apple's original
    sudo mount -uw /
    sudo cp -X "$PLUG" "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib"   # the wrapper dlopen's this
    cp -X "$PLUG" ~/Desktop/libMTLIGCCompilerPlugin.APPLE-BACKUP.dylib # extra off-volume backup

## 3. Install the wrapper + translator
    sudo cp -X ~/IrisXeMetal/build/irisxe_plugin/libxlat.dylib "$BUNDLE/libxlat.dylib"
    sudo cp -X ~/IrisXeMetal/build/irisxe_plugin/libMTLIGCCompilerPlugin.dylib "$PLUG"
    sudo codesign -f -s - "$BUNDLE/libxlat.dylib"            # ad-hoc sign (unsigned dylibs may be refused)
    sudo codesign -f -s - "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib"
    sudo codesign -f -s - "$PLUG"

## 4. Reseal and reboot
    sudo bless --mount / --bootefi --create-snapshot
    sudo reboot
(If `bless --create-snapshot` is unavailable/!errors on this build, with authenticated-root disabled the live
mount may persist; otherwise use `sudo kmutil install --volume-root / --update-all` or reapply after reboot. The
snapshot step is what makes the edit survive reboot on a sealed system.)

## 5. Verify the plugin is live (TEST boot = IrisXe TEST)
Boot IrisXe TEST, log in, then:
    codesign -dv /System/Library/.../libMTLIGCCompilerPlugin.dylib 2>&1   # should be ad-hoc
    ls -l "$BUNDLE"/libMTLIGCCompilerPlugin*.dylib libxlat.dylib
Run the compute test WITHOUT our --xlat patch (the plugin should now do the translation at compile time):
    ~/IrisXeMetal/build/irisxe_mtltest/irisxemtl          # plain; expect PASS if plugin works for CS
    # NOTE: CS-in-plugin IS now implemented (rewriteCompute). If compute compile-fails cleanly here (device/pipeline
    # error, no Gen11 ever submitted), the driver likely validates the Intel `cks` checksum we left stale -> fall
    # back to `irisxemtl --xlat re/diag-accel21/xlat3` (the proven per-process route) and note it for the cks TODO.
Run the triangle WITHOUT --xlat:
    ~/IrisXeMetal/build/irisxe_rendertest/irisxemtl        # expect triangle PASS (VS/PS translated)
Watch /var/log/IrisXeAccel.log for a clean run (no FAULT12, GPUStart!=0). To see the plugin translate, it logs to
the compiler service log; or trust the on-device result.

## 6. If a compile fails / app can't get a device
The wrapper fails a compile if translation fails (never passes Gen11 to the GPU). If an app that needs an
unimplemented path (compute INTC, pipeline images) breaks, that path isn't handled yet — fall back (step 7) and use
the per-process --xlat tools meanwhile.

## 7. ROLLBACK (restore Apple's original)
    sudo mount -uw /
    sudo cp -X "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib" "$PLUG"   # or the ~/Desktop backup
    sudo rm -f "$BUNDLE/libMTLIGCCompilerPlugin.orig.dylib" "$BUNDLE/libxlat.dylib"
    sudo codesign -f -s - "$PLUG"   # (restores to the unsigned original; re-seal)
    sudo bless --mount / --bootefi --create-snapshot
    sudo reboot
Re-enable SIP from recoveryOS when done testing: `csrutil enable` + `csrutil authenticated-root enable`.

## Scope / TODO
- IMPLEMENTED: VS (type 0) + PS (type 2) reply rewriting -> the 3D triangle and any VS/PS workload. Offline-verified.
- IMPLEMENTED (code-complete, UNTESTED on device): CS (type 3, INTC program) rebuild in rewriteCompute
  (plugin.cpp:160) — translates each kernel simd=0, grows the INTC program, fixes heap@+20 / unpadded@+36 + the
  outer reply total. OPEN RISK: the per-kernel Intel `cks` checksum (KERN_HDR+0) is left STALE (can't reproduce it);
  if the driver validates it the compile fails cleanly (no Gen11 to the GPU) and compute falls back to --xlat. TODO
  if that happens: identify/recompute cks. First on-device test is step 5 above.
- TODO: the other AIRNT emitters (PipelineImage(s), Dylib, Builtin) are still refused -> those paths fall back.
