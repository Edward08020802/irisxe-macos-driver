// IrisXe compiler-plugin wrapper (offline prototype for milestone 5).
//
// Stands in for Apple's libMTLIGCCompilerPlugin.dylib (the Intel backend MTLCompilerService loads for the
// Ice Lake Metal driver): every export forwards to Apple's plugin, and the compile entry points then
// replace the Gen11 kernels in the reply with Gen12 (Tiger Lake) kernels produced and verified by
// libxlat (tools/xlat/gen11to12.cpp). A reply with any kernel that fails translation is turned into a
// compile failure: Gen11 code must never reach a Gen12 GPU.
//
// Reply layout (see tools/igcreply.py): {u32 1, u32 type, u32 0x10, u32 size+0x10} + serialized
// AIR::SCompilerOutput<Stage> (u64 size at +0; pointer fields are offsets from its start) + u32 trailer.
//   VS: kernel ptr +0x4f61, u32 size +0x4f69.  PS: ptrs +0x52f8[3] (SIMD8/16/32), sizes +0x5310[3].
//   CS: an "INTC" OpenCL-style program binary inside the blob (not handled yet -> compile fails).
// New kernels are appended after the serialized blob (old ones stay as dead bytes), padded to 64 bytes
// like Apple's, and the pointer/size fields and both size words are updated.
//
// Environment: IRISXE_PLUGIN_REAL (path of Apple's plugin), IRISXE_PLUGIN_LOG=1 (log to stderr).
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include <os/log.h>
#include <unistd.h>

#define EXPORT extern "C" __attribute__((visibility("default")))

// When installed system-wide, the wrapper REPLACES Apple's plugin at the standard path, so Apple's original must
// first be renamed to this ".orig" path (see tools/irisxe_plugin/INSTALL.md); the wrapper dlopen's that. Override
// with IRISXE_PLUGIN_REAL for offline testing. If we ever dlopen ourselves (misinstall), init() aborts instead of
// recursing.
// Apple's original MUST keep the exact filename "libMTLIGCCompilerPlugin.dylib": at MTLCompilerCreate it finds its
// sibling libigc.dylib by dladdr(self) -> find "libMTLIGCCompilerPlugin.dylib" in its own path -> replace with
// "libigc.dylib". A ".orig" infix breaks that match and it aborts ("Couldn't open IGC Library ... does not exist").
// So we keep the original under its real name in a subdirectory that also has libigc.dylib beside it (see INSTALL.md).
static const char *kRealPlugin =
    "/System/Library/Extensions/AppleIntelGraphicsShared.bundle/Contents/MacOS/irisxe_real/libMTLIGCCompilerPlugin.dylib";

typedef int (*XlatFn)(const void *, size_t, int, void **, size_t *, char **);
static XlatFn g_xlat;
static bool g_log;

#define PLUGIN_EXPORTS(X)                                                                          \
  X(AIRNTClone) X(AIRNTDispose) X(AIRNTDisposeCompilationContext) X(AIRNTEmitAssembly)               \
  X(AIRNTEmitBuiltinExecutableImage) X(AIRNTEmitDylibImage) X(AIRNTEmitExecutableImage)             \
  X(AIRNTEmitObject) X(AIRNTEmitPipelineImage) X(AIRNTEmitPipelineImages)                            \
  X(AIRNTGetBuiltinFunctionId) X(AIRNTGetComputeFunctionId) X(AIRNTGetDefaultArch)                   \
  X(AIRNTGetFragmentFunctionId) X(AIRNTGetFunctionId) X(AIRNTGetLLVMVersion)                         \
  X(AIRNTGetLegalizationPasses) X(AIRNTGetMeshFunctionId) X(AIRNTGetMostCompatibleArch)              \
  X(AIRNTGetObjectFunctionId) X(AIRNTGetPreferredAIRArch) X(AIRNTGetSupportedArchs)                  \
  X(AIRNTGetSupportedBitcodeVersion) X(AIRNTGetSupportedImpls) X(AIRNTGetTileFunctionId)             \
  X(AIRNTGetVendorName) X(AIRNTGetVersion) X(AIRNTGetVertexFunctionId) X(AIRNTInit)                  \
  X(AIRNTInitCompilationContext) X(AIRNTParseCommandLineOptions) X(AIRNTSupportsArch)                \
  X(AIRNTSupportsEmitBuiltinExecutableImage) X(AIRNTSupportsEmitExecutableImage)                     \
  X(AIRNTSupportsTarget) X(AIRNTSupportsThreads) X(GetComputeFunctionId) X(GetFragmentFunctionId)    \
  X(GetFunctionId) X(GetMeshFunctionId) X(GetObjectFunctionId) X(GetVertexFunctionId)                \
  X(MTLCompilerBuildRequestWithSerializedBitcode) X(MTLCompilerCreate) X(MTLCompilerDelete)          \
  X(MTLCompilerReleaseReply)

// real_<name>: Apple's implementation, resolved at load time
#define DECL_REAL(n) extern "C" { __attribute__((visibility("hidden"), used)) void *real_##n = nullptr; }
PLUGIN_EXPORTS(DECL_REAL)

static void logf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void logf(const char *fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  os_log(OS_LOG_DEFAULT, "irisxe-plugin %{public}s", buf);  // (log show is broken on this host, but harmless)
  // Log to DARWIN_USER_CACHE_DIR/irisxe-plugin.log — the sandboxed MTLCompilerService daemon can write here (it is
  // where Metal writes its own functions.data cache). Read it from a shell at the same per-user path.
  static char logpath[1200];
  static int inited;
  if (!inited) {
    inited = 1;
    char dir[1024];
    size_t n = confstr(_CS_DARWIN_USER_CACHE_DIR, dir, sizeof dir);  // returns a trailing-slash path
    if (n > 0 && n < sizeof dir) snprintf(logpath, sizeof logpath, "%sirisxe-plugin.log", dir);
    else snprintf(logpath, sizeof logpath, "/tmp/irisxe-plugin.log");
  }
  FILE *lf = fopen(logpath, "a");
  if (lf) { fputs(buf, lf); fclose(lf); }
  if (g_log) { fputs("[irisxe-plugin] ", stderr); fputs(buf, stderr); }
}

// A kernel the translator refused, as hex in os_log lines ("HEX <tag> <offset> <bytes>", 384 bytes per line), so
// runtime-only compiles (pipeline options airc cannot reproduce) can be rebuilt offline from a `log stream` capture:
// tools/irisxe_plugin/hexlog2krn.py. The daemon sandbox blocks file writes, so the log is the only way out.
static void logHex(const char *tag, const uint8_t *p, size_t n) {
  static const char kx[] = "0123456789abcdef";
  for (size_t off = 0; off < n; off += 384) {
    char hx[2 * 384 + 1];
    size_t m = n - off < 384 ? n - off : 384;
    for (size_t i = 0; i < m; i++) { hx[2 * i] = kx[p[off + i] >> 4]; hx[2 * i + 1] = kx[p[off + i] & 15]; }
    hx[2 * m] = 0;
    logf("HEX %s %zu %s\n", tag, off, hx);
  }
}

__attribute__((constructor)) static void init() {
  g_log = getenv("IRISXE_PLUGIN_LOG") != nullptr;
  const char *path = getenv("IRISXE_PLUGIN_REAL") ? getenv("IRISXE_PLUGIN_REAL") : kRealPlugin;
  // Recursion guard: never dlopen ourselves (a misinstall where `path` is this very image).
  Dl_info self;
  if (dladdr((void *)&init, &self) && self.dli_fname) {
    char rp[4096], rs[4096];
    if (realpath(path, rp) && realpath(self.dli_fname, rs) && !strcmp(rp, rs)) {
      fprintf(stderr, "[irisxe-plugin] refusing to load myself (%s) — Apple's original must be at %s\n", rp, path);
      abort();
    }
  }
  void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    fprintf(stderr, "[irisxe-plugin] cannot load %s: %s\n", path, dlerror());
    abort();
  }
#define RESOLVE(n)                                                                                  \
  if (!(real_##n = dlsym(h, #n))) {                                                                 \
    fprintf(stderr, "[irisxe-plugin] missing %s\n", #n);                                           \
    abort();                                                                                        \
  }
  PLUGIN_EXPORTS(RESOLVE)
  Dl_info di;
  std::string xl = "libxlat.dylib";
  if (dladdr((void *)&init, &di) && di.dli_fname) {
    std::string me = di.dli_fname;
    xl = me.substr(0, me.rfind('/') + 1) + "libxlat.dylib";
  }
  void *x = dlopen(xl.c_str(), RTLD_NOW | RTLD_LOCAL);
  g_xlat = x ? (XlatFn)dlsym(x, "xlat_gen11_to_gen12") : nullptr;
  if (!g_xlat) {
    fprintf(stderr, "[irisxe-plugin] cannot load %s: %s\n", xl.c_str(), dlerror());
    abort();
  }
  logf("=== init pid=%d loaded %s + %s ===\n", getpid(), path, xl.c_str());
}

// Plain forwarders: tail-jump to Apple's code with every argument register and the stack untouched.
#define FORWARD(n)                                                                                  \
  EXPORT __attribute__((naked)) void n() { __asm__("jmpq *_real_" #n "(%rip)"); }
FORWARD(AIRNTClone) FORWARD(AIRNTDispose) FORWARD(AIRNTDisposeCompilationContext)
FORWARD(AIRNTEmitAssembly) FORWARD(AIRNTEmitObject) FORWARD(AIRNTGetBuiltinFunctionId)
FORWARD(AIRNTGetComputeFunctionId) FORWARD(AIRNTGetDefaultArch) FORWARD(AIRNTGetFragmentFunctionId)
FORWARD(AIRNTGetFunctionId) FORWARD(AIRNTGetLLVMVersion) FORWARD(AIRNTGetLegalizationPasses)
FORWARD(AIRNTGetMeshFunctionId) FORWARD(AIRNTGetMostCompatibleArch) FORWARD(AIRNTGetObjectFunctionId)
FORWARD(AIRNTGetPreferredAIRArch) FORWARD(AIRNTGetSupportedArchs) FORWARD(AIRNTGetSupportedBitcodeVersion)
FORWARD(AIRNTGetSupportedImpls) FORWARD(AIRNTGetTileFunctionId) FORWARD(AIRNTGetVendorName)
FORWARD(AIRNTGetVersion) FORWARD(AIRNTGetVertexFunctionId) FORWARD(AIRNTInit)
FORWARD(AIRNTInitCompilationContext) FORWARD(AIRNTParseCommandLineOptions) FORWARD(AIRNTSupportsArch)
FORWARD(AIRNTSupportsEmitExecutableImage) FORWARD(AIRNTSupportsTarget) FORWARD(AIRNTSupportsThreads)
FORWARD(GetComputeFunctionId) FORWARD(GetFragmentFunctionId) FORWARD(GetFunctionId)
FORWARD(GetMeshFunctionId) FORWARD(GetObjectFunctionId) FORWARD(GetVertexFunctionId)
FORWARD(MTLCompilerCreate) FORWARD(MTLCompilerDelete) FORWARD(MTLCompilerReleaseReply)

/////////////////////////////////////////////////////////////////////////////////////////////////
// reply rewriting

static uint32_t rd32(const std::vector<uint8_t> &b, size_t o) { uint32_t v; memcpy(&v, &b[o], 4); return v; }
static uint64_t rd64(const std::vector<uint8_t> &b, size_t o) { uint64_t v; memcpy(&v, &b[o], 8); return v; }
static void wr32(std::vector<uint8_t> &b, size_t o, uint32_t v) { memcpy(&b[o], &v, 4); }
static void wr64(std::vector<uint8_t> &b, size_t o, uint64_t v) { memcpy(&b[o], &v, 8); }

// Kernels end with zero padding to 64 bytes (an all-zero 8-byte chunk is never an instruction).
static size_t unpadded(const uint8_t *k, size_t n) {
  while (n >= 8 && !memcmp(k + n - 8, "\0\0\0\0\0\0\0\0", 8))
    n -= 8;
  return n;
}

struct KernelSlot {
  size_t ptrOff, sizeOff; // offsets of the u64 pointer / u32 size fields in the serialized struct
  int simd;
};

static size_t roundup64(size_t n) { return (n + 63) & ~(size_t)63; }

// Compute (type 3) reply: the blob is [serialized SCompilerOutputComputeShader struct][INTC program], where
// blob[0] (u64) = the program's offset in the blob and the program sits at the very end (verified on real replies:
// nothing follows it, and no struct field encodes the program/kernel sizes — only reply[12]=total does). The INTC
// program (tools/oclbin.py): PROG_HDR "<7I" {magic,ver,dev,ptrsz,nk,step,plsz} + plsz program-patch bytes, then nk
// kernels, each KERN_HDR "<IQIIIIIII" {cks(u32), h(u64 name-hash), namesz, kplsz, heap, gsh, dsh, ssh, unpad} +
// name + ISA(heap bytes, `unpad` used) + gsh + dsh + ssh + kernel-patch(kplsz). We translate each kernel's `unpad`
// ISA bytes to Gen12 (simd 0, as the per-process compute win did), keep the per-kernel trailing heap margin
// (heap - roundup64(unpad)) identical, update heap+unpad, and rebuild the program contiguously.
// NOTE: cks (u32 at KERN_HDR+0) is an Intel per-kernel checksum we cannot yet reproduce; we leave it stale. If the
// driver validates it at reply-parse time the compile fails cleanly (safe: no Gen11 reaches the GPU) and the app
// falls back to the per-process --xlat tool. TODO: identify cks and recompute. Verified layout:
// re/diag-accel21/vadd_cs_reply.bin.
static bool rewriteCompute(const std::vector<uint8_t> &r, std::vector<uint8_t> &out) {
  const uint32_t base = 0x10;
  if (r.size() < base + 16) return false;
  std::vector<uint8_t> blob(r.begin() + base, r.end());
  uint64_t po = rd64(blob, 0);
  if (po + 28 > blob.size()) { logf("CS: bad program offset %#llx\n", (unsigned long long)po); return false; }
  if (rd32(blob, po) != 0x494e5443u) { logf("CS: no INTC magic at blob+%#llx\n", (unsigned long long)po); return false; }
  uint32_t nk = rd32(blob, po + 16), plsz = rd32(blob, po + 24);
  std::vector<uint8_t> prog(blob.begin() + po, blob.end());  // old program
  std::vector<uint8_t> np(prog.begin(), prog.begin() + 28 + plsz);  // header + program patch list (unchanged)
  size_t o = 28 + plsz;
  int done = 0;
  for (uint32_t i = 0; i < nk; i++) {
    if (o + 40 > prog.size()) return false;
    uint32_t namesz = rd32(prog, o + 12), kplsz = rd32(prog, o + 16), heap = rd32(prog, o + 20);
    uint32_t gsh = rd32(prog, o + 24), dsh = rd32(prog, o + 28), ssh = rd32(prog, o + 32), unpad = rd32(prog, o + 36);
    size_t isaOff = o + 40 + namesz;
    size_t tail = (size_t)gsh + dsh + ssh + kplsz;
    if (isaOff + heap + tail > prog.size()) { logf("CS k%u: block past program end\n", i); return false; }
    void *oo = nullptr; size_t olen = 0; char *log = nullptr;
    int ok = g_xlat(&prog[isaOff], unpad, 0, &oo, &olen, &log);
    if (log) { logf("CS k%u: %s", i, log); free(log); }
    if (!ok) {
      free(oo);
      logf("CS k%u: translation failed\n", i);
      char tag[64];
      snprintf(tag, sizeof tag, "p%d-cs-k%u-%u", getpid(), i, unpad);
      logHex(tag, &prog[isaOff], unpad);
      return false;
    }
    size_t extra = heap - roundup64(unpad);              // preserve the kernel's trailing margin
    size_t newheap = roundup64(olen) + extra;
    std::vector<uint8_t> kh(prog.begin() + o, prog.begin() + o + 40);
    wr32(kh, 20, (uint32_t)newheap);
    wr32(kh, 36, (uint32_t)olen);
    np.insert(np.end(), kh.begin(), kh.end());                                  // KERN_HDR (heap/unpad updated)
    np.insert(np.end(), prog.begin() + o + 40, prog.begin() + o + 40 + namesz); // name
    size_t at = np.size();
    np.resize(at + newheap, 0);
    memcpy(&np[at], oo, olen); free(oo);                                        // new Gen12 ISA, zero-padded
    np.insert(np.end(), prog.begin() + isaOff + heap, prog.begin() + isaOff + heap + tail); // state heaps + patches
    o = isaOff + heap + tail;
    done++;
  }
  if (!done) return false;
  out.assign(r.begin(), r.begin() + base);              // reply header
  out.insert(out.end(), blob.begin(), blob.begin() + po); // struct part (unchanged; blob[0]=po stays valid)
  out.insert(out.end(), np.begin(), np.end());            // rebuilt program
  wr32(out, 12, (uint32_t)out.size());                    // reply total = base + new blob size (no trailer)
  return true;
}

// Returns false (and leaves *out empty) if the reply cannot be fully translated.
static bool rewriteReply(const void *reply, size_t replySize, std::vector<uint8_t> &out) {
  if (replySize < 0x14)
    return false;
  std::vector<uint8_t> r((const uint8_t *)reply, (const uint8_t *)reply + replySize);
  uint32_t ver = rd32(r, 0), type = rd32(r, 4), base = rd32(r, 8);
  if (ver != 1 || base != 0x10) {
    logf("unexpected reply header %u %u %#x\n", ver, type, base);
    return false;
  }
  uint64_t blob = rd64(r, base); // serialized struct size (incl. appended data)
  if (base + blob + 4 > r.size()) {
    logf("reply blob size %#llx past end %#zx\n", (unsigned long long)blob, r.size());
    return false;
  }
  std::vector<KernelSlot> slots;
  if (type == 0) {
    slots.push_back({0x4f61, 0x4f69, 8});
  } else if (type == 2) {
    for (int i = 0; i < 3; i++)
      slots.push_back({(size_t)0x52f8 + 8 * i, (size_t)0x5310 + 4 * i, 8 << i});
  } else if (type == 3) {
    return rewriteCompute(r, out);   // INTC program rebuild (own blob-size model)
  } else {
    logf("reply type %u not translated (tessellation/other not supported yet)\n", type);
    return false;
  }
  uint32_t trailer = rd32(r, base + blob);
  std::vector<uint8_t> nb(r.begin() + base, r.begin() + base + blob); // serialized blob
  int done = 0;
  for (const KernelSlot &s : slots) {
    uint64_t p = rd64(nb, s.ptrOff);
    uint32_t n = rd32(nb, s.sizeOff);
    if (!p || !n)
      continue;
    if (p + n > nb.size()) {
      logf("kernel %#llx+%#x past blob end\n", (unsigned long long)p, n);
      return false;
    }
    size_t len = unpadded(&nb[p], n);
    void *o = nullptr;
    size_t olen = 0;
    char *log = nullptr;
    int ok = g_xlat(&nb[p], len, s.simd, &o, &olen, &log);
    if (log) {
      logf("SIMD%d kernel: %s", s.simd, log);
      free(log);
    }
    if (!ok) {
      free(o);
      char tag[64];
      snprintf(tag, sizeof tag, "p%d-type%u-simd%d-%zu", getpid(), type, s.simd, len);
      logHex(tag, &nb[p], len);
      return false;
    }
    size_t at = nb.size(), padded = (olen + 63) & ~(size_t)63;
    nb.resize(at + padded, 0);
    memcpy(&nb[at], o, olen);
    free(o);
    wr64(nb, s.ptrOff, at);
    wr32(nb, s.sizeOff, (uint32_t)padded);
    done++;
  }
  if (!done) {
    logf("reply without kernels\n");
    return false;
  }
  wr64(nb, 0, nb.size());
  out.assign(r.begin(), r.begin() + base);
  out.insert(out.end(), nb.begin(), nb.end());
  out.resize(out.size() + 4);
  wr32(out, out.size() - 4, trailer);
  wr32(out, 12, (uint32_t)(nb.size() + base));
  return true;
}

// Replies we hand out: Apple's buffer belongs to its compiler object; ours are kept until the next
// rewrite on the same thread (the caller copies the reply before compiling the next function).
static thread_local std::vector<uint8_t> t_reply;

static bool fixReply(void **reply, size_t *replySize) {
  if (!reply || !*reply || !replySize)
    return false;
  uint32_t ty = *replySize >= 8 ? *(const uint32_t *)((const uint8_t *)*reply + 4) : 0xffffffffu;
  std::vector<uint8_t> nr;
  bool rok = rewriteReply(*reply, *replySize, nr);
  logf("fixReply replyType=%u insize=%zu -> %s\n", ty, *replySize, rok ? "translated" : "NOT-translated");
  if (!rok)
    return false;
  t_reply.swap(nr);
  *reply = t_reply.data();
  *replySize = t_reply.size();
  return true;
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// compile entry points

typedef bool (*EmitExecFn)(void *, const void *, size_t, void *, void *, uint32_t, const void *, void *,
                           void **, size_t *, char **);
EXPORT bool AIRNTEmitExecutableImage(void *ctx, const void *bc, size_t bcSize, void *a4, void *a5,
                                     uint32_t subType, const void *script, void *a8, void **reply,
                                     size_t *replySize, char **err) {
  logf("ENTER AIRNTEmitExecutableImage subType=%u bcSize=%zu\n", subType, bcSize);
  bool ok = ((EmitExecFn)real_AIRNTEmitExecutableImage)(ctx, bc, bcSize, a4, a5, subType, script, a8,
                                                          reply, replySize, err);
  if (!ok)
    return ok;
  if (!fixReply(reply, replySize)) {
    logf("AIRNTEmitExecutableImage: Gen12 translation failed, failing the compile\n");
    return false;
  }
  return true;
}

// MTLCompilerBuildRequestWithSerializedBitcode(compiler, key, ?, flags, bitcode, size, &reply,
// &replySize, ?, ?, &stats, &statsSize, &errorString); 0 = success
typedef int (*BuildFn)(void *, const void *, void *, uint32_t, const void *, size_t, void **, size_t *,
                       void *, void *, void **, size_t *, char **);
EXPORT int MTLCompilerBuildRequestWithSerializedBitcode(void *c, const void *key, void *a3, uint32_t flags,
                                                        const void *bc, size_t bcSize, void **reply,
                                                        size_t *replySize, void *a9, void *a10,
                                                        void **stats, size_t *statsSize, char **err) {
  logf("ENTER MTLCompilerBuildRequestWithSerializedBitcode bcSize=%zu flags=%#x\n", bcSize, flags);
  int rc = ((BuildFn)real_MTLCompilerBuildRequestWithSerializedBitcode)(
      c, key, a3, flags, bc, bcSize, reply, replySize, a9, a10, stats, statsSize, err);
  if (rc != 0)
    return rc;
  if (!fixReply(reply, replySize)) {
    logf("MTLCompilerBuildRequestWithSerializedBitcode: Gen12 translation failed\n");
    return 1;
  }
  return 0;
}

// Entry points whose reply layout is not handled yet: refuse instead of returning Gen11 code.
#define REFUSE(n, ret)                                                                              \
  EXPORT long n() {                                                                                 \
    logf(#n ": not supported by the IrisXe wrapper yet\n");                                         \
    return ret;                                                                                     \
  }
REFUSE(AIRNTEmitPipelineImage, 0)
REFUSE(AIRNTEmitPipelineImages, 0)
REFUSE(AIRNTEmitDylibImage, 0)
REFUSE(AIRNTEmitBuiltinExecutableImage, 0)
EXPORT bool AIRNTSupportsEmitBuiltinExecutableImage() { return false; }
