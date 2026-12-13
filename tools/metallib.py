#!/usr/bin/env python3
"""Minimal reader for Apple .metallib files (MTLB container, format 2.x).

Usage:
  metallib.py list <file.metallib>             one line per function: type, name, bitcode size, AIR/Metal version
  metallib.py extract <file.metallib> <outdir>  writes <outdir>/<index>_<name>.bc (+ index.json)

Universal (0xCAFEBABE) files are accepted; the air64 slice (cputype 0x01000017) is used.
Layout (reverse-engineered, matches the files shipped with macOS 26):
  0x00 "MTLB", u16 platform, u16 ver major, u16 ver minor, u8 lib type, u8 os, u16 os major, u16 os minor
  0x10 u64 file size
  0x18 (u64 off, u64 size) x 4: function list, public metadata, private metadata, bitcode
  function list: u32 count, then per function: u32 entry size (incl. itself), tags (char[4] tag, u16 len, data) until ENDT.
  Tags: NAME (C string), TYPE (u8), HASH (32 bytes), OFFT (3 x u64: public md, private md, bitcode;
  relative to their sections), MDSZ (u64 bitcode size), VERS (u16 air major/minor, metal major/minor).
"""
import json, os, re, struct, sys

FN_TYPES = {0: "vertex", 1: "fragment", 2: "kernel", 3: "unqualified", 4: "visible", 5: "extern",
            6: "intersection", 7: "mesh", 8: "object"}


CPU_TYPE_AIR64 = 0x01000017


def air_slice(data):
    """A universal (fat, 0xCAFEBABE) file holds an AIR slice (cputype 0x01000017) next to precompiled
    applegpu slices (e.g. QuartzCore's default.metallib); return the AIR slice's bytes."""
    if data[:4] != b"\xca\xfe\xba\xbe":
        return data
    n, = struct.unpack_from(">I", data, 4)
    for k in range(n):
        cpu, sub, off, size, align = struct.unpack_from(">5I", data, 8 + 20 * k)
        if cpu == CPU_TYPE_AIR64:
            return data[off:off + size]
    raise ValueError("universal file without an air64 slice")


def parse(path):
    data = air_slice(open(path, "rb").read())
    if data[:4] != b"MTLB":
        raise ValueError(f"{path}: not a metallib")
    hdr = {}
    (hdr["platform"], hdr["ver_major"], hdr["ver_minor"], hdr["lib_type"], hdr["os"], hdr["os_major"],
     hdr["os_minor"]) = struct.unpack_from("<HHHBBHH", data, 4)
    hdr["file_size"], = struct.unpack_from("<Q", data, 0x10)
    secs = struct.unpack_from("<8Q", data, 0x18)
    fl_off, fl_size, pub_off, pub_size, prv_off, prv_size, bc_off, bc_size = secs
    count, = struct.unpack_from("<I", data, fl_off)
    p = fl_off + 4
    funcs = []
    for _ in range(count):
        esize, = struct.unpack_from("<I", data, p)
        q, end = p + 4, p + esize  # size includes this field
        f = {}
        while q < end:
            tag = data[q:q + 4].decode("latin1")
            q += 4
            if tag == "ENDT":
                break
            ln, = struct.unpack_from("<H", data, q)
            q += 2
            v = data[q:q + ln]
            q += ln
            if tag == "NAME":
                f["name"] = v.rstrip(b"\0").decode()
            elif tag == "TYPE":
                f["type"] = FN_TYPES.get(v[0], str(v[0]))
            elif tag == "HASH":
                f["hash"] = v.hex()
            elif tag == "OFFT":
                f["pub_off"], f["prv_off"], f["bc_off"] = struct.unpack_from("<3Q", v)
            elif tag == "MDSZ":
                f["bc_size"], = struct.unpack_from("<Q", v)
            elif tag == "VERS":
                f["air"] = "%d.%d" % struct.unpack_from("<HH", v, 0)
                f["metal"] = "%d.%d" % struct.unpack_from("<HH", v, 4)
            else:
                f.setdefault("other", {})[tag] = v.hex()
        p = end
        funcs.append(f)
    for f in funcs:
        o = bc_off + f["bc_off"]
        f["bitcode"] = data[o:o + f["bc_size"]]
    return hdr, funcs


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:80]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    cmd, path = sys.argv[1], sys.argv[2]
    hdr, funcs = parse(path)
    if cmd == "list":
        print("# %s: format %d.%d os %#x %d.%d, %d functions" % (
            path, hdr["ver_major"], hdr["ver_minor"], hdr["os"], hdr["os_major"], hdr["os_minor"], len(funcs)))
        for i, f in enumerate(funcs):
            print("%3d %-11s %7d air %s metal %s  %s" % (
                i, f.get("type"), f.get("bc_size", 0), f.get("air"), f.get("metal"), f.get("name")))
    elif cmd == "extract":
        out = sys.argv[3]
        os.makedirs(out, exist_ok=True)
        idx = []
        for i, f in enumerate(funcs):
            fn = "%03d_%s.bc" % (i, safe(f.get("name", "noname")))
            open(os.path.join(out, fn), "wb").write(f["bitcode"])
            idx.append({k: v for k, v in f.items() if k != "bitcode"} | {"file": fn})
        json.dump({"source": path, "header": hdr, "functions": idx}, open(os.path.join(out, "index.json"), "w"),
                  indent=1)
        print("%d functions -> %s" % (len(funcs), out))
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
