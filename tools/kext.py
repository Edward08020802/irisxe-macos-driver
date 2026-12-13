#!/usr/bin/env python3
"""Small static-analysis helper for kexts dumped by kcdump.py.

Usage (CLI):
  kext.py <kextdir> funcs <regex>        list functions whose demangled name matches
  kext.py <kextdir> dis <name|0xaddr>    disassemble one function (symbolized)
  kext.py <kextdir> str <regex>          find C strings and the functions that reference them
  kext.py <kextdir> xref <name|0xaddr>   find call/jmp/lea sites that reference an address
"""
import bisect, json, os, re, subprocess, sys
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_REG_RIP


class Kext:
    def __init__(self, d):
        self.dir = d
        self.segs = json.load(open(os.path.join(d, "segments.json")))
        self.data = {}
        for s in self.segs:
            p = os.path.join(d, s["name"].strip("_") + ".bin")
            if os.path.exists(p):
                self.data[s["name"]] = (s["vmaddr"], open(p, "rb").read())
        self.syms = []  # (addr, mangled, demangled)
        mangled = [l.split(" ", 1) for l in open(os.path.join(d, "symbols.txt")).read().splitlines()]
        dem = open(os.path.join(d, "symbols.demangled.txt")).read().splitlines()
        for (a, m), dl in zip(mangled, dem):
            self.syms.append((int(a, 16), m, dl.split(" ", 1)[1]))
        self.syms.sort()
        self.addrs = [s[0] for s in self.syms]
        self.text = self.section("__TEXT", "__text")
        self.md = Cs(CS_ARCH_X86, CS_MODE_64)
        self.md.detail = True

    def section(self, seg, sect):
        for s in self.segs:
            if s["name"] == seg:
                for c in s["sections"]:
                    if c["name"] == sect:
                        return c
        return None

    def read(self, addr, n):
        for base, buf in self.data.values():
            if base <= addr < base + len(buf):
                o = addr - base
                return buf[o:o + n]
        return b""

    def sym_at(self, addr):
        i = bisect.bisect_right(self.addrs, addr) - 1
        if i < 0:
            return None, 0
        a, m, d = self.syms[i]
        return d, addr - a

    def symname(self, addr):
        d, off = self.sym_at(addr)
        if d is None:
            return hex(addr)
        return d if off == 0 else f"{d}+{off:#x}"

    def resolve(self, name):
        if name.startswith("0x"):
            return int(name, 16)
        for a, m, d in self.syms:
            if name in (m, d):
                return a
        cands = [(a, d) for a, m, d in self.syms if d.startswith(name)]
        if len(cands) == 1:
            return cands[0][0]
        raise SystemExit(f"ambiguous/unknown {name}: {[c[1] for c in cands[:10]]}")

    def func_end(self, addr):
        i = bisect.bisect_right(self.addrs, addr)
        end = self.text["addr"] + self.text["size"]
        while i < len(self.addrs) and self.addrs[i] <= addr:
            i += 1
        return min(self.addrs[i] if i < len(self.addrs) else end, end)

    def cstring(self, addr, maxlen=200):
        b = self.read(addr, maxlen)
        z = b.find(b"\0")
        return b[: z if z >= 0 else maxlen].decode("latin1")

    def disasm(self, addr, end=None):
        end = end or self.func_end(addr)
        code = self.read(addr, end - addr)
        for ins in self.md.disasm(code, addr):
            yield ins

    def annotate(self, ins):
        """Return a comment describing the target of rip-relative/immediate operands."""
        notes = []
        for op in ins.operands:
            tgt = None
            if op.type == X86_OP_MEM and op.mem.base == X86_REG_RIP:
                tgt = ins.address + ins.size + op.mem.disp
            elif op.type == X86_OP_IMM and ins.mnemonic.startswith(("call", "j")):
                tgt = op.imm
            if tgt is None:
                continue
            cs = self.section("__TEXT", "__cstring")
            if cs and cs["addr"] <= tgt < cs["addr"] + cs["size"]:
                notes.append(repr(self.cstring(tgt)))
            else:
                notes.append(self.symname(tgt))
        return "  ; " + ", ".join(notes) if notes else ""

    def print_func(self, addr):
        print(f"{self.symname(addr)}:")
        for ins in self.disasm(addr):
            print(f"  {ins.address:x}: {ins.mnemonic:8} {ins.op_str}{self.annotate(ins)}")

    def refs_to(self, targets):
        """Yield (insn, target) for every instruction in __text referencing any address in targets."""
        # Sweep function by function so data/padding between functions can't desync decoding.
        t0, tn = self.text["addr"], self.text["addr"] + self.text["size"]
        starts = sorted({a for a in self.addrs if t0 <= a < tn} | {t0})
        self.md.skipdata = True
        for i, st in enumerate(starts):
            en = starts[i + 1] if i + 1 < len(starts) else tn
            yield from self._refs_in(st, en, targets)
        self.md.skipdata = False

    def _refs_in(self, st, en, targets):
        for ins in self.md.disasm(self.read(st, en - st), st):
            if ins.id == 0:
                continue
            for op in ins.operands:
                tgt = None
                if op.type == X86_OP_MEM and op.mem.base == X86_REG_RIP:
                    tgt = ins.address + ins.size + op.mem.disp
                elif op.type == X86_OP_IMM:
                    tgt = op.imm
                if tgt is not None and tgt in targets:
                    yield ins, tgt

    def strings(self, pattern):
        cs = self.section("__TEXT", "__cstring")
        blob = self.read(cs["addr"], cs["size"])
        rx = re.compile(pattern, re.I)
        out = {}
        pos = 0
        for chunk in blob.split(b"\0"):
            s = chunk.decode("latin1")
            if s and rx.search(s):
                out[cs["addr"] + pos] = s
            pos += len(chunk) + 1
        return out


def main():
    k = Kext(sys.argv[1])
    cmd, arg = sys.argv[2], sys.argv[3]
    if cmd == "funcs":
        rx = re.compile(arg)
        for a, m, d in k.syms:
            if rx.search(d):
                print(f"{a:x} {d}")
    elif cmd == "dis":
        k.print_func(k.resolve(arg))
    elif cmd == "str":
        found = k.strings(arg)
        refs = {}
        for ins, t in k.refs_to(set(found)):
            refs.setdefault(t, []).append(k.symname(ins.address))
        for a, s in found.items():
            print(f"{a:x} {s!r}")
            for r in refs.get(a, []):
                print(f"      <- {r}")
    elif cmd == "xref":
        t = k.resolve(arg)
        for ins, _ in k.refs_to({t}):
            print(f"{ins.address:x} {ins.mnemonic} {ins.op_str}   in {k.symname(ins.address)}")


if __name__ == "__main__":
    main()
