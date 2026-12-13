#!/usr/bin/env python3
"""Decode IrisXeProbe's results after a test boot.

Reads the "IrisXeProbe" property from the I/O registry (ioreg) or from a saved plist, prints the raw values and
what they mean (fuses -> DSS/EU counts, frequencies, stolen memory, firmware's display mode).
  tools/irisxe_probe/decode.py              live (ioreg), also saves re/probe/probe-<date>.plist
  tools/irisxe_probe/decode.py file.plist   saved copy
Field layouts: Linux i915 (ext/linux/drivers/gpu/drm/i915).
"""
import datetime, os, plistlib, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def u32(d):
    """ioreg exports 32-bit OSNumbers as signed integers; make them unsigned again."""
    if isinstance(d, dict):
        return {k: u32(v) for k, v in d.items()}
    if isinstance(d, int) and d < 0:
        return d & 0xFFFFFFFF
    return d


def load(argv):
    if len(argv) > 1:
        with open(argv[1], "rb") as f:
            data = plistlib.load(f)
        return data.get("IrisXeProbe", data)
    raw = subprocess.run(["ioreg", "-r", "-c", "IrisXeProbe", "-a", "-l"], capture_output=True).stdout
    if not raw.strip():
        sys.exit("IrisXeProbe is not in the I/O registry (not loaded, or probe declined: see the kernel log)")
    entries = plistlib.loads(raw)
    props = entries[0]["IrisXeProbe"]
    out = os.path.join(ROOT, "re", "probe")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "probe-%s.plist" % datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    with open(path, "wb") as f:
        plistlib.dump({"IrisXeProbe": props}, f)
    print("saved", os.path.relpath(path, ROOT))
    return props


def bits(v, hi, lo):
    return (v >> lo) & ((1 << (hi - lo + 1)) - 1)


def popcount(v):
    return bin(v).count("1")


def main():
    p = u32(load(sys.argv))
    raw = p.get("mmio_raw", {})
    fw = p.get("mmio_forcewake", {})

    def reg(name):
        # prefer the value read under forcewake (GT/render domains read 0 while the GT sleeps)
        return fw.get(name, raw.get(name))

    print("== PCI")
    for k in ("vendor", "device", "revision", "subsys_vendor", "subsys_id", "command", "GGC", "MSAC",
              "BDSM_lo", "BDSM_hi", "ASLS", "bar0_lo", "bar0_hi", "bar2_lo", "bar2_hi"):
        if k in p:
            print("  %-14s 0x%08x" % (k, p[k]))
    ggc = p.get("GGC", 0)
    gms = bits(ggc, 15, 8)
    stolen = gms * 32 if gms < 0xF0 else (gms - 0xF0 + 1) * 4
    gtt = {0: 0, 1: 2, 2: 4, 3: 8}[bits(ggc, 7, 6)]
    bdsm = (p.get("BDSM_hi", 0) << 32 | p.get("BDSM_lo", 0)) & ~0xFFFFF
    print("  stolen memory %d MB at 0x%x, GGTT %d MB, OpRegion 0x%x" % (stolen, bdsm, gtt, p.get("ASLS", 0)))

    print("== MMIO (raw = no writes; fw = GT/render held awake)")
    names = sorted(set(raw) | set(fw))
    for n in names:
        r, f = raw.get(n), fw.get(n)
        print("  %-24s raw %-12s fw %s" % (n, "-" if r is None else "0x%08x" % r, "-" if f is None else "0x%08x" % f))
    for k in ("mode", "fw_gt_ack", "fw_render_ack", "fw_released", "FPGA_DBG_before", "FPGA_DBG_after", "DC_STATE_EN"):
        if k in p:
            print("  %-24s 0x%x" % (k, p[k]))

    print("== GT")
    dss, eud, sl, vd = reg("GT_DSS_ENABLE"), reg("EU_DISABLE"), reg("GT_SLICE_ENABLE"), reg("VEBOX_VDBOX_DISABLE")
    if dss is not None:
        ndss = popcount(dss & 0xFFFF)
        eu_per_dss = 2 * (8 - popcount((eud or 0) & 0xFF))
        print("  DSS enable 0x%x -> %d dual-subslices x %d EUs = %d EUs (i5-1135G7 spec: 80)" %
              (dss, ndss, eu_per_dss, ndss * eu_per_dss))
        print("  Apple's Gen11 reading of 0x913C (subslice DISABLE mask): popcount(~0x%x & 0xff) = %d subslices"
              % (dss, popcount(~dss & 0xFF)))
    if sl is not None:
        print("  slice enable 0x%x" % sl)
    if vd is not None:
        print("  VDBOX disable 0x%x, VEBOX disable 0x%x" % (bits(vd, 7, 0), bits(vd, 19, 16)))
    cap = reg("RP_STATE_CAP")
    if cap is not None:
        print("  freq RP0 %d MHz, RP1 %d MHz, RPn %d MHz" % (bits(cap, 7, 0) * 50, bits(cap, 15, 8) * 50,
                                                          bits(cap, 23, 16) * 50))
    rpm = reg("RPM_CONFIG0")
    if rpm is not None:
        xtal = {0: 24.0, 1: 19.2, 2: 38.4, 3: 25.0}.get(bits(rpm, 5, 3))
        shift = bits(rpm, 2, 1)
        if xtal:
            print("  crystal %.1f MHz, timestamp %.3f MHz" % (xtal, xtal / (1 << (3 - shift))))
    core = reg("GT_CORE_STATUS")
    if core is not None:
        print("  GT core status 0x%x (RC state field %d)" % (core, bits(core, 2, 0)))

    print("== Display (as the firmware left it)")
    src = raw.get("PIPESRC_A")
    if src is not None:
        print("  pipe A source %d x %d" % (bits(src, 31, 16) + 1, bits(src, 15, 0) + 1))
    pc = raw.get("PLANE_CTL_1_A")
    if pc is not None:
        print("  plane 1A enabled %d, format field %d, tiling %d; stride %d bytes; surface GGTT 0x%x" %
              (bits(pc, 31, 31), bits(pc, 27, 23), bits(pc, 12, 10), (raw.get("PLANE_STRIDE_1_A", 0) & 0x7FF) * 64,
               raw.get("PLANE_SURF_1_A", 0) & ~0xFFF))
    ddi = raw.get("TRANS_DDI_FUNC_CTL_A")
    if ddi is not None:
        print("  transcoder A DDI func: enabled %d, port select %d, mode %d, bpc field %d" %
              (bits(ddi, 31, 31), bits(ddi, 30, 27), bits(ddi, 26, 24), bits(ddi, 22, 20)))
    pp = raw.get("PP_STATUS")
    if pp is not None:
        print("  panel power on %d" % bits(pp, 31, 31))


if __name__ == "__main__":
    main()
