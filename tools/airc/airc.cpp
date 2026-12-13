// airc: compile one AIR function (bitcode extracted from a .metallib, see tools/metallib.py) with Apple's
// own Intel Metal compiler plugin (libMTLIGCCompilerPlugin.dylib -> libigc.dylib), the way
// MTLCompilerService does for an Ice Lake Mac, and write the plugin's reply (serialized compiler output).
//
//   airc --list-archs
//   airc [--arch N] [--bcver V] [--air M.m|none] [--fc all0|all1|i=v,...] [--max-threads N]
//        [--ll out.ll] (--vertex|--fragment|--compute) in.bc out.reply
//
// Steps (all with Apple's own libraries from this Mac, nothing modified):
//  1. GPUCompiler's libLLVM parses the AIR bitcode (current AIR 2.8 / Apple LLVM 32023); function
//     constants are specialized (see specialize()); libGPUCompiler's MTLDowngradeAIRModule lowers it to
//     AIR 2.6 (--air), the newest version the plugin asks for.
//  2. libGPUCompiler's MTLWriteAIRBitcodeToMemoryBuffer re-writes it in the older bitcode format the
//     plugin asks for (AIRNTGetSupportedBitcodeVersion = 0xf3e -> MTLBitcodeVersion 4, as in MTLCompiler's
//     getSerializedModule). libigc's own LLVM is ~4.0/7.0 and cannot read current bitcode.
//  3. The plugin's exported AIRNT entry points compile it for the chosen Intel arch. The per-function
//     "script" is an Air::FunctionScript flatbuffer; we build a minimal one (union type + empty stage
//     table, so every option takes its default).
// Reverse-engineered; see PLAN.md "Second corpus".
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

// The plugin resolves its LLVM symbols (parseBitcodeFile, LLVMContext, Triple, ...) from the host process
// (flat namespace). MTLCompilerService gets them from GPUCompiler's libLLVM, so load libGPUCompiler
// (which pulls in libLLVM) first, globally.
static const char *kGPUCompiler =
    "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/Libraries/libGPUCompiler.dylib";
static const char *kPlugin =
    "/System/Library/Extensions/AppleIntelGraphicsShared.bundle/Contents/MacOS/libMTLIGCCompilerPlugin.dylib";

typedef void *(*AIRNTInitFn)();
typedef void (*AIRNTGetSupportedArchsFn)(void *ctx, uint32_t **cpuTypes, uint32_t **subTypes, size_t *count);
typedef uint32_t (*AIRNTGetSupportedBitcodeVersionFn)();
// AIRNTEmitExecutableImage(ctx, bitcode, size, ?, ?, subtype, script, ?, &reply, &replySize, &errorString);
// script points at the Air::FunctionScript root table (flatbuffers GetRoot), not at the buffer start.
typedef bool (*AIRNTEmitExecutableImageFn)(void *ctx, const void *bc, size_t bcSize, void *, void *,
                                           uint32_t subType, const void *script, void *, void **reply,
                                           size_t *replySize, char **err);
// LLVM C API (from GPUCompiler's libLLVM) and libGPUCompiler.
typedef void *(*LLVMContextCreateFn)();
typedef void *(*LLVMCreateMemoryBufferWithMemoryRangeCopyFn)(const char *, size_t, const char *);
typedef int (*LLVMParseBitcodeInContext2Fn)(void *ctx, void *buf, void **mod);
typedef char *(*LLVMPrintModuleToStringFn)(void *mod);
typedef const char *(*LLVMGetBufferStartFn)(void *buf);
typedef size_t (*LLVMGetBufferSizeFn)(void *buf);
typedef void *(*MTLWriteAIRBitcodeToMemoryBufferFn)(void *mod, unsigned version);
// MTLDowngradeAIRModule(module, llvm::VersionTuple word 0 = major | minor << 32, flags) -> success (libGPUCompiler; MTLCompiler's
// downgradeAndLoadModuleRequest passes the target AIR version this way)
typedef bool (*MTLDowngradeAIRModuleFn)(void *mod, uint64_t toVersion, uint32_t flags);

// Function-constant specialization (what Metal does before calling the backend). AIR keeps each
// function constant as `@<name>.MTL_FC_INIT_<index>_<type>` (section "air.fc_initializer",
// externally_initialized, undef). We give it a value, make it a plain constant, replace
// air.normalize_function_constant_predicate(c) by zext(c != 0), and fold. Values: "--fc all0" / "all1" (every
// constant 0 / 1 or all-ones), or "--fc 3=1,7=0x10" (by index; unlisted ones become 0).
// Without --fc the module is passed on unspecialized.
struct LLVMApi {
  void *(*GetFirstGlobal)(void *), *(*GetNextGlobal)(void *);
  void *(*GetFirstFunction)(void *), *(*GetNextFunction)(void *);
  const char *(*GetValueName2)(void *, size_t *);
  void *(*GlobalGetValueType)(void *), *(*TypeOf)(void *);
  unsigned (*GetIntTypeWidth)(void *);
  void *(*ConstInt)(void *, unsigned long long, int);
  void (*SetInitializer)(void *, void *), (*SetExternallyInitialized)(void *, int),
      (*SetGlobalConstant)(void *, int);
  void *(*GetFirstUse)(void *), *(*GetNextUse)(void *), *(*GetUser)(void *);
  void *(*GetOperand)(void *, unsigned), *(*IsAConstantInt)(void *), *(*IsACallInst)(void *);
  unsigned long long (*ConstIntGetZExtValue)(void *);
  void (*ReplaceAllUsesWith)(void *, void *), (*InstructionEraseFromParent)(void *);
  void *(*CreatePassBuilderOptions)();
  void *(*RunPasses)(void *, const char *, void *, void *);
  char *(*GetErrorMessage)(void *);
  void *(*GetModuleContext)(void *), *(*CreateBuilderInContext)(void *);
  void (*PositionBuilderBefore)(void *, void *), (*DisposeBuilder)(void *);
  void *(*BuildICmp)(void *, int, void *, void *, const char *);
  void *(*BuildZExt)(void *, void *, void *, const char *);
  void *(*ConstNull)(void *);
  bool load() {
#define L(f) if (!(*(void **)&f = dlsym(RTLD_DEFAULT, "LLVM" #f))) { fprintf(stderr, "missing LLVM%s\n", #f); return false; }
    L(GetFirstGlobal) L(GetNextGlobal) L(GetFirstFunction) L(GetNextFunction) L(GetValueName2)
    L(GlobalGetValueType) L(TypeOf) L(GetIntTypeWidth) L(ConstInt) L(SetInitializer)
    L(SetExternallyInitialized) L(SetGlobalConstant) L(GetFirstUse) L(GetNextUse) L(GetUser)
    L(GetOperand) L(IsAConstantInt) L(IsACallInst) L(ConstIntGetZExtValue) L(ReplaceAllUsesWith)
    L(InstructionEraseFromParent) L(CreatePassBuilderOptions) L(RunPasses) L(GetErrorMessage)
    L(GetModuleContext) L(CreateBuilderInContext) L(PositionBuilderBefore) L(DisposeBuilder)
    L(BuildICmp) L(BuildZExt) L(ConstNull)
#undef L
    return true;
  }
  bool run(void *mod, const char *pipeline) {
    void *err = RunPasses(mod, pipeline, nullptr, CreatePassBuilderOptions());
    if (err) { fprintf(stderr, "passes '%s': %s\n", pipeline, GetErrorMessage(err)); return false; }
    return true;
  }
};

// Returns the number of function constants found (-1 on error); prints the values used.
static int specialize(LLVMApi &A, void *mod, const std::string &spec) {
  if (spec.empty())
    return 0; // no --fc: leave function constants alone
  std::vector<std::pair<int, unsigned long long>> byIndex;
  long long all = -1;
  if (spec == "all0") all = 0;
  else if (spec == "all1") all = 1;
  else if (!spec.empty()) {
    size_t p = 0;
    while (p < spec.size()) {
      size_t c = spec.find(',', p), e = spec.find('=', p);
      if (c == std::string::npos) c = spec.size();
      if (e == std::string::npos || e > c) { fprintf(stderr, "bad --fc item\n"); return -1; }
      byIndex.push_back({atoi(spec.substr(p, e - p).c_str()), strtoull(spec.substr(e + 1, c - e - 1).c_str(), 0, 0)});
      p = c + 1;
    }
  }
  int n = 0;
  for (void *g = A.GetFirstGlobal(mod); g; g = A.GetNextGlobal(g)) {
    size_t len = 0;
    const char *nm = A.GetValueName2(g, &len);
    std::string name(nm, len);
    size_t k = name.find(".MTL_FC_INIT_");
    if (k == std::string::npos) continue;
    int idx = atoi(name.c_str() + k + 13);
    void *ty = A.GlobalGetValueType(g);
    unsigned w = A.GetIntTypeWidth(ty);
    unsigned long long v = all < 0 ? 0 : (all == 0 ? 0 : (w == 8 && name.back() == 'b' ? 1 : ~0ull));
    for (auto &bi : byIndex)
      if (bi.first == idx) v = bi.second;
    A.SetInitializer(g, A.ConstInt(ty, v, 0));
    A.SetExternallyInitialized(g, 0);
    A.SetGlobalConstant(g, 1);
    fprintf(stderr, "  fc %d %s = %#llx\n", idx, name.substr(0, k).c_str(), v);
    n++;
  }
  if (!n) return 0;
  // air.is_function_constant_defined(@c) -> true: every function constant gets a value here
  for (void *f = A.GetFirstFunction(mod); f; f = A.GetNextFunction(f)) {
    size_t len = 0;
    const char *nm = A.GetValueName2(f, &len);
    if (std::string(nm, len) != "air.is_function_constant_defined") continue;
    std::vector<void *> calls;
    for (void *u = A.GetFirstUse(f); u; u = A.GetNextUse(u))
      if (A.IsACallInst(A.GetUser(u))) calls.push_back(A.GetUser(u));
    for (void *c : calls) {
      A.ReplaceAllUsesWith(c, A.ConstInt(A.TypeOf(c), 1, 0));
      A.InstructionEraseFromParent(c);
    }
  }
  // air.normalize_function_constant_predicate(c) -> zext(c != 0); the passes below fold it once the
  // constants are known (some predicates are computed from several constants in a static ctor)
  void *bld = A.CreateBuilderInContext(A.GetModuleContext(mod));
  for (void *f = A.GetFirstFunction(mod); f; f = A.GetNextFunction(f)) {
    size_t len = 0;
    const char *nm = A.GetValueName2(f, &len);
    if (std::string(nm, len).rfind("air.normalize_function_constant_predicate", 0) != 0) continue;
    std::vector<void *> calls;
    for (void *u = A.GetFirstUse(f); u; u = A.GetNextUse(u))
      if (A.IsACallInst(A.GetUser(u))) calls.push_back(A.GetUser(u));
    for (void *c : calls) {
      void *arg = A.GetOperand(c, 0);
      A.PositionBuilderBefore(bld, c);
      void *ne = A.BuildICmp(bld, 33 /* LLVMIntNE */, arg, A.ConstNull(A.TypeOf(arg)), "fcpred");
      void *z = A.BuildZExt(bld, ne, A.TypeOf(c), "fcpred.z");
      A.ReplaceAllUsesWith(c, z);
      A.InstructionEraseFromParent(c);
    }
  }
  A.DisposeBuilder(bld);
  for (int round = 0; round < 3; round++) // static ctors -> globals -> branches
    if (!A.run(mod, "globalopt,function(sccp,instcombine,simplifycfg,adce),globaldce")) return -1;
  return n;
}

// Air::FunctionScript root: field 2 = union type (1 vertex, 2 fragment, 3 compute), field 3 = union value
// (the stage table). Stage-table fields are given as (field index, u32 value); absent ones take their
// defaults. Compute: field 1 is read into MTLIntelCompilerInput+0x24 (the plugin's
// FunctionCtx::generateComputeKey); left at 0, libigc spins forever, so we pass a thread count there.
static std::vector<uint8_t> makeScript(uint8_t stage, const std::vector<std::pair<int, uint32_t>> &fields) {
  int nf = 0;
  for (auto &f : fields) nf = std::max(nf, f.first + 1);
  size_t vt = 28, vtSize = 4 + 2 * nf, tbl = (vt + vtSize + 3) & ~(size_t)3;
  std::vector<uint8_t> b(tbl + 4 + 4 * nf, 0);
  auto u16 = [&](size_t o, uint16_t v) { memcpy(&b[o], &v, 2); };
  auto u32 = [&](size_t o, uint32_t v) { memcpy(&b[o], &v, 4); };
  u32(0, 16);                   // root table at 16
  u16(4, 12); u16(6, 12);       // root vtable at 4: vtable size 12, table size 12
  u16(8, 0); u16(10, 0);        //   fields 0, 1 absent
  u16(12, 4); u16(14, 8);       //   field 2 (type) at table+4, field 3 (value) at table+8
  u32(16, 12);                  // root table: soffset to vtable (16 - 12 = 4)
  b[20] = stage;                // union type
  u32(24, (uint32_t)(tbl - 24)); // union value: uoffset from 24 -> stage table
  u16(vt, (uint16_t)vtSize); u16(vt + 2, (uint16_t)(4 + 4 * nf)); // stage vtable
  u32(tbl, (uint32_t)(tbl - vt)); // stage table: soffset to its vtable
  for (auto &f : fields) {
    u16(vt + 4 + 2 * f.first, (uint16_t)(4 + 4 * f.first));
    u32(tbl + 4 + 4 * f.first, f.second);
  }
  return b;
}

static bool readFile(const char *p, std::vector<uint8_t> &out) {
  FILE *f = fopen(p, "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  out.resize(n);
  bool ok = fread(out.data(), 1, n, f) == (size_t)n;
  fclose(f);
  return ok;
}

static bool writeFile(const char *p, const void *d, size_t n) {
  FILE *f = fopen(p, "wb");
  if (!f) { perror(p); return false; }
  bool ok = fwrite(d, 1, n, f) == n;
  fclose(f);
  return ok;
}

#define SYM(h, T, name)                                                   \
  auto name = (T##Fn)dlsym(h, #name);                                     \
  if (!name) { fprintf(stderr, "missing symbol %s\n", #name); return 1; }

int main(int argc, char **argv) {
  int arch = -1, stage = 0, bcver = -1;
  bool listArchs = false;
  const char *llOut = nullptr;
  std::string fcSpec;
  int maxThreads = 1024;
  const char *pluginPath = kPlugin;
  // AIR version the module is downgraded to first (MTLDowngradeAIRModule). The plugin's
  // AIRNTGetPreferredAIRArch knows macOS 13 -> air64 subtype 9 and 14 -> 10 (AIR 2.6) only; current
  // AIR 2.8 intrinsics (e.g. read_texture with a sampler operand) make libigc misbehave or hang.
  int airMajor = 2, airMinor = 6;
  std::vector<const char *> pos;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--arch" && i + 1 < argc) arch = atoi(argv[++i]);
    else if (a == "--bcver" && i + 1 < argc) bcver = atoi(argv[++i]);
    else if (a == "--ll" && i + 1 < argc) llOut = argv[++i];
    else if (a == "--fc" && i + 1 < argc) fcSpec = argv[++i];
    else if (a == "--max-threads" && i + 1 < argc) maxThreads = atoi(argv[++i]);
    else if (a == "--plugin" && i + 1 < argc) pluginPath = argv[++i]; // e.g. the IrisXe wrapper
    else if (a == "--air" && i + 1 < argc) {
      if (sscanf(argv[++i], "%d.%d", &airMajor, &airMinor) != 2) airMajor = 0; // "--air none"
    }
    else if (a == "--list-archs") listArchs = true;
    else if (a == "--vertex") stage = 1;
    else if (a == "--fragment") stage = 2;
    else if (a == "--compute") stage = 3;
    else pos.push_back(argv[i]);
  }
  void *gc = dlopen(kGPUCompiler, RTLD_NOW | RTLD_GLOBAL);
  if (!gc) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
  void *h = dlopen(pluginPath, RTLD_NOW | RTLD_LOCAL);
  if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
  SYM(h, AIRNTInit, AIRNTInit);
  SYM(h, AIRNTGetSupportedArchs, AIRNTGetSupportedArchs);
  SYM(h, AIRNTGetSupportedBitcodeVersion, AIRNTGetSupportedBitcodeVersion);
  SYM(h, AIRNTEmitExecutableImage, AIRNTEmitExecutableImage);
  SYM(RTLD_DEFAULT, LLVMContextCreate, LLVMContextCreate);
  SYM(RTLD_DEFAULT, LLVMCreateMemoryBufferWithMemoryRangeCopy, LLVMCreateMemoryBufferWithMemoryRangeCopy);
  SYM(RTLD_DEFAULT, LLVMParseBitcodeInContext2, LLVMParseBitcodeInContext2);
  SYM(RTLD_DEFAULT, LLVMPrintModuleToString, LLVMPrintModuleToString);
  SYM(RTLD_DEFAULT, LLVMGetBufferStart, LLVMGetBufferStart);
  SYM(RTLD_DEFAULT, LLVMGetBufferSize, LLVMGetBufferSize);
  SYM(gc, MTLWriteAIRBitcodeToMemoryBuffer, MTLWriteAIRBitcodeToMemoryBuffer);
  SYM(gc, MTLDowngradeAIRModule, MTLDowngradeAIRModule);

  void *ctx = AIRNTInit();
  uint32_t *cpu = nullptr, *sub = nullptr;
  size_t n = 0;
  AIRNTGetSupportedArchs(ctx, &cpu, &sub, &n);
  if (listArchs) {
    for (size_t i = 0; i < n; i++) printf("%zu: cputype %#x subtype %#x\n", i, cpu[i], sub[i]);
    printf("supported bitcode version: %#x\n", AIRNTGetSupportedBitcodeVersion());
    return 0;
  }
  if (pos.size() != 2 || !stage) {
    fprintf(stderr, "usage: airc [--arch N] [--bcver V] [--fc all0|all1|i=v,...] [--ll out.ll] "
                    "(--vertex|--fragment|--compute) in.bc out.reply\n");
    return 2;
  }
  if (arch < 0) arch = (int)n - 2;  // default: first Ice Lake entry (8A51)
  if (bcver < 0) {
    uint32_t v = AIRNTGetSupportedBitcodeVersion();  // mapping from MTLCompiler getSerializedModule
    bcver = v == 0xf3e ? 4 : v == 0xeda ? 3 : v == 0x7919 ? 5 : v == 0x7d17 ? 6 : 0;
  }
  std::vector<uint8_t> in;
  if (!readFile(pos[0], in)) { fprintf(stderr, "cannot read %s\n", pos[0]); return 1; }

  void *lctx = LLVMContextCreate();
  void *mbuf = LLVMCreateMemoryBufferWithMemoryRangeCopy((const char *)in.data(), in.size(), pos[0]);
  void *mod = nullptr;
  bool textIR = std::string(pos[0]).size() > 3 &&
                std::string(pos[0]).compare(std::string(pos[0]).size() - 3, 3, ".ll") == 0;
  if (textIR) { // textual AIR (e.g. an edited --ll dump), for experiments
    auto parseIR = (int (*)(void *, void *, void **, char **))dlsym(RTLD_DEFAULT, "LLVMParseIRInContext");
    char *msg = nullptr;
    if (!parseIR || parseIR(lctx, mbuf, &mod, &msg) || !mod) {
      fprintf(stderr, "cannot parse AIR text %s: %s\n", pos[0], msg ? msg : "?");
      return 1;
    }
  } else if (LLVMParseBitcodeInContext2(lctx, mbuf, &mod) || !mod) {
    fprintf(stderr, "cannot parse AIR bitcode %s\n", pos[0]);
    return 1;
  }
  LLVMApi A;
  if (!A.load()) return 1;
  int nfc = specialize(A, mod, fcSpec);
  if (nfc < 0) return 1;
  if (airMajor &&
      !MTLDowngradeAIRModule(mod, (uint32_t)airMajor | ((uint64_t)airMinor << 32), 0)) {
    fprintf(stderr, "MTLDowngradeAIRModule to AIR %d.%d failed\n", airMajor, airMinor);
    return 1;
  }
  if (llOut) {
    char *s = LLVMPrintModuleToString(mod);
    writeFile(llOut, s, strlen(s));
  }
  void *old = MTLWriteAIRBitcodeToMemoryBuffer(mod, (unsigned)bcver);
  if (!old) { fprintf(stderr, "MTLWriteAIRBitcodeToMemoryBuffer(version %d) failed\n", bcver); return 1; }
  const void *bc = LLVMGetBufferStart(old);
  size_t bcSize = LLVMGetBufferSize(old);

  std::vector<std::pair<int, uint32_t>> fields;
  if (stage == 3) fields.push_back({1, (uint32_t)maxThreads});
  std::vector<uint8_t> script = makeScript((uint8_t)stage, fields);
  void *reply = nullptr;
  size_t replySize = 0;
  char *err = nullptr;
  bool ok = AIRNTEmitExecutableImage(ctx, bc, bcSize, nullptr, nullptr, sub[arch], script.data() + 16, nullptr,
                                     &reply, &replySize, &err);
  if (err && *err) fprintf(stderr, "plugin message: %s\n", err);
  if (!ok || !reply) { fprintf(stderr, "compile failed (ok=%d reply=%p)\n", ok, reply); return 1; }
  if (!writeFile(pos[1], reply, replySize)) return 1;
  printf("OK %s -> %s (%zu bytes, bitcode v%d %zu bytes)\n", pos[0], pos[1], replySize, bcver, bcSize);
  return 0;
}
