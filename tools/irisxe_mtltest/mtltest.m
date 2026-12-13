// irisxemtl: minimal Metal COMPUTE smoke test for the Iris Xe (Tiger Lake) bring-up.
//
// Purpose (milestone: "the GPU actually executes work"): enumerate Metal devices, pick the Intel one, compile a
// trivial compute kernel, run it over N elements, read back and verify. This exercises the WHOLE execution path that
// the kernel driver now exposes at stage 2 — user client, command queue/buffer, buffers in the GART, dispatch, the
// CSB/interrupt retire our plugin translates — WITHOUT needing the Gen11->Gen12 shader translator: it uses Apple's
// stock compiler, so the kernel comes out as Gen11 ISA. Three outcomes, all informative:
//   * PASS (correct results): the pipeline works AND a trivial kernel's Gen11 ISA already runs on Gen12. Big.
//   * RAN but WRONG results: pipeline works; only the shader ISA needs translation (wire in libxlat next).
//   * HANG at waitUntilCompleted / device==nil / compile error: pipeline or driver-init problem to debug from the log.
// Every step prints before it runs, so if it hangs you can see where (Ctrl-C to abort). The process is named
// "irisxemtl" so IrisXeAccel's stage-2 client gate (irisxe-client=irisxemtl) lets ONLY this tool touch the GPU.
//
// Build: tools/irisxe_mtltest/build.sh  ->  build/irisxe_mtltest/irisxemtl
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <unistd.h>
#import <mach/mach.h>
#import <mach/mach_vm.h>
#include <time.h>
#include <dirent.h>
#define STEP(...) do { fprintf(stderr, "[irisxemtl u%.3f] ", clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6); \
                       fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } while (0)

// ---- Gen11->Gen12 ISA in-place patch (kernel-only compute proof) -----------------------------------------------
// RE result (re/diag-accel21/README.md): the user-space driver (libigdmd) writes the compiled shader ISA into a
// GPU-mapped IGAccelResource that is also mapped into THIS process; the kernel never copies the ISA. So after the
// compute pipeline is built, the Gen11 ISA is somewhere in our own writable memory. We scan our task for the exact
// Gen11 kernel bytes (from the offline-extracted vadd_gen11.krn) and overwrite them in place with the verified
// Gen12 translation (vadd_gen12.bin), then dispatch. No kext change, no SIP/SSV. --xlat g11 g12 enables it;
// --find-only scans + patches but does NOT dispatch (safe to run on any boot, never wedges the GPU).
static unsigned char *readFile(const char *p, size_t *len) {
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(n); if (fread(b, 1, n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    fclose(f); *len = n; return b;
}
// Scan this task's writable, non-shared regions for `pat` (patLen bytes). For each hit with >= newLen bytes of room
// before the region end, optionally overwrite with `repl`. Returns number of matches; writes `patched` with how many
// were overwritten. Reports headroom (zero bytes after the match) so we can see whether growing 192->232 is safe.
static int gForce = 0;   // --force: overwrite even without trailing zero room (spill into the neighbour), as long as
                         // newLen bytes still fit inside the same VM region. Used to replace the packed live
                         // instruction-heap copy, whose 40-byte growth lands in the adjacent (unused) SIMD variant.
static int scanPatch(const unsigned char *pat, size_t patLen, const unsigned char *repl, size_t newLen,
                     int doWrite, int *patched) {
    int hits = 0; *patched = 0;
    mach_vm_address_t addr = 1; mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info; mach_msg_type_number_t cnt;
    mach_port_t obj;
    while (1) {
        cnt = VM_REGION_BASIC_INFO_COUNT_64;
        if (mach_vm_region(mach_task_self(), &addr, &size, VM_REGION_BASIC_INFO_64,
                           (vm_region_info_t)&info, &cnt, &obj) != KERN_SUCCESS) break;
        if ((info.protection & VM_PROT_WRITE) && (info.protection & VM_PROT_READ) && !info.reserved) {
            unsigned char *base = (unsigned char *)(uintptr_t)addr;
            size_t n = (size_t)size;
            for (size_t i = 0; i + patLen <= n; i++) {
                if (base[i] != pat[0] || memcmp(base + i, pat, patLen)) continue;
                size_t room = 0; while (i + patLen + room < n && base[i + patLen + room] == 0 && room < 512) room++;
                STEP("  ISA match @%p (region %p+%#zx prot%d) trailing-zero room=%zu need-extra=%zu",
                     base + i, (void *)(uintptr_t)addr, n, info.protection, room, newLen > patLen ? newLen - patLen : 0);
                // Classify the copy: dump 32 bytes BEFORE and 48 AFTER the kernel so we can tell a packed GPU
                // instruction heap (preceded/followed by other kernels/state) from an isolated cache copy (padding).
                char pre[128] = "", post[160] = "";
                for (int k = 0; k < 32 && i >= (size_t)(32 - k); k++) sprintf(pre + strlen(pre), "%02x", base[i - 32 + k]);
                for (int k = 0; k < 48 && i + patLen + k < n; k++) sprintf(post + strlen(post), "%02x", base[i + patLen + k]);
                STEP("    pre32=%s", pre);
                STEP("    post48=%s", post);
                hits++;
                // Only ever overwrite into trailing ZERO bytes. Spilling into non-zero bytes corrupts live data
                // (proved 2026-10-24: a --force spill hit malloc metadata and aborted the process). gForce is kept
                // only to allow a same-size-or-smaller replacement; it never licenses clobbering non-zero bytes.
                int fits = (newLen <= patLen) || (room >= newLen - patLen);
                if (doWrite && fits) {
                    memcpy(base + i, repl, newLen); (*patched)++;
                    STEP("  -> overwrote %zu bytes with Gen12 ISA", newLen);
                } else if (doWrite) {
                    STEP("  -> SKIP overwrite: would grow %zu bytes into non-zero data (unsafe)", newLen - patLen);
                }
                i += patLen - 1;
            }
        }
        addr += size;
    }
    return hits;
}

// Patch every <base>.g11 -> <base>.g12 pair in `dir`. Returns total matches; *patched = total overwritten.
static int patchAll(const char *dir, int doWrite, int *patched) {
    *patched = 0; int total = 0;
    DIR *d = opendir(dir); if (!d) { STEP("  (cannot open xlat dir %s)", dir); return 0; }
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t L = strlen(e->d_name);
        if (L < 4 || strcmp(e->d_name + L - 4, ".g11")) continue;
        char p11[1024], p12[1024];
        snprintf(p11, sizeof(p11), "%s/%s", dir, e->d_name);
        snprintf(p12, sizeof(p12), "%s/%.*s.g12", dir, (int)(L - 4), e->d_name);
        size_t n11 = 0, n12 = 0;
        unsigned char *g11 = readFile(p11, &n11), *g12 = readFile(p12, &n12);
        if (!g11 || !g12) { STEP("  (skip %s: missing .g12)", e->d_name); free(g11); free(g12); continue; }
        int pt = 0, h = scanPatch(g11, n11, g12, n12, doWrite, &pt);
        STEP("  variant %.*s: %d match(es), %d overwritten (g11 %zuB -> g12 %zuB)",
             (int)(L - 4), e->d_name, h, pt, n11, n12);
        total += h; *patched += pt;
        free(g11); free(g12);
    }
    closedir(d);
    return total;
}

// Walk this task's writable regions (now INCLUDING shared ones — GPU resources are shared mappings); call
// fn(base,size,shared) for each. Returns when fn returns non-zero.
typedef int (^regionBlock)(unsigned char *base, size_t n, int shared);
static void forEachRegion(regionBlock fn) {
    mach_vm_address_t addr = 1; mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info; mach_msg_type_number_t cnt; mach_port_t obj;
    while (1) {
        cnt = VM_REGION_BASIC_INFO_COUNT_64;
        if (mach_vm_region(mach_task_self(), &addr, &size, VM_REGION_BASIC_INFO_64,
                           (vm_region_info_t)&info, &cnt, &obj) != KERN_SUCCESS) break;
        if ((info.protection & VM_PROT_WRITE) && (info.protection & VM_PROT_READ) && !info.reserved)
            if (fn((unsigned char *)(uintptr_t)addr, (size_t)size, info.shared ? 1 : 0)) return;
        addr += size;
    }
}
static inline uint32_t rd32(const unsigned char *p) { uint32_t v; memcpy(&v, p, 4); return v; }

// Pure inspection (no dispatch): (1) find the GPGPU_WALKER (header 0x7105000d) and report the executed SIMD width;
// (2) report every copy of each kernel variant with its region's shared/private flag and trailing room. The GPU
// reads from the SHARED instruction heap, so the shared copies are the ones that matter for a real patch/repoint.
static void dumpDispatchState(const char *xlatDir) {
    __block int walkers = 0;
    forEachRegion(^int(unsigned char *base, size_t n, int shared) {
        for (size_t i = 0; i + 60 <= n; i += 4) {
            if (rd32(base + i) != 0x7105000dU) continue;
            uint32_t dw1 = rd32(base + i + 4), dw4 = rd32(base + i + 16);
            uint32_t simd = (dw4 >> 30) & 3;
            const char *sn = simd == 0 ? "SIMD8" : simd == 1 ? "SIMD16" : simd == 2 ? "SIMD32" : "?";
            STEP("GPGPU_WALKER @%p (%s) idDescOffset=%u SIMD=%u(%s) Xdim=%u Ydim=%u", base + i, shared ? "SHARED" : "priv",
                 dw1 & 0x3f, simd, sn, rd32(base + i + 28), rd32(base + i + 40));
            walkers++;
        }
        return 0;
    });
    if (!walkers) STEP("no GPGPU_WALKER (0x7105000d) found");
    DIR *d = opendir(xlatDir); if (!d) return; struct dirent *e;
    while ((e = readdir(d))) {
        size_t L = strlen(e->d_name);
        if (L < 4 || strcmp(e->d_name + L - 4, ".g11")) continue;
        char p11[1024]; snprintf(p11, sizeof(p11), "%s/%s", xlatDir, e->d_name);
        size_t kn = 0; unsigned char *k = readFile(p11, &kn); if (!k) continue;
        __block int tot = 0, sh = 0;
        forEachRegion(^int(unsigned char *base, size_t n, int shared) {
            for (size_t i = 0; i + kn <= n; i++) {
                if (base[i] != k[0] || memcmp(base + i, k, kn)) continue;
                size_t room = 0; while (i + kn + room < n && base[i + kn + room] == 0 && room < 512) room++;
                if (shared || tot < 2)
                    STEP("  %.*s @%p %s region %p+%#zx room=%zu", (int)(L - 4), e->d_name, base + i,
                         shared ? "SHARED" : "priv", base, n, room);
                tot++; sh += shared; i += kn - 1;
            }
            return 0;
        });
        STEP("  %.*s: %d copy(ies) total, %d in SHARED regions", (int)(L - 4), e->d_name, tot, sh);
        free(k);
    }
    closedir(d);
}

static const char *kSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void vadd(device const float* a [[buffer(0)]],\n"
    "                 device const float* b [[buffer(1)]],\n"
    "                 device float* o       [[buffer(2)]],\n"
    "                 uint i [[thread_position_in_grid]]) { o[i] = a[i] + b[i]; }\n";

// Each STEP line carries the uptime in ms (CLOCK_UPTIME_RAW = the kernel's mach_absolute_time clock), matching the
// "u<ms>" stamps in IrisXeAccel's event trace (/var/log/IrisXeAccel.log), so tool steps line up with GPU events.
int main(int argc, const char **argv) {
    @autoreleasepool {
        // irisxemtl --archive <out.bin>: compile + build the pipeline into an MTLBinaryArchive and serialize it, then
        // exit WITHOUT dispatching (no GPU work). The archive holds the driver's compiled kernel (Gen11 ISA) for
        // offline translation. irisxemtl --use-archive <in.bin> [N]: build the pipeline ONLY from that archive
        // (fail on miss, so the driver must take the kernel from the file) and run the normal test.
        // --xlat <dir> patches every <base>.g11->.g12 pair in <dir> (compiler-output caches pre-encode + the
        // instruction heap post-encode) then dispatches. --find-only <dir> scans+reports only, never dispatches.
        const char *archiveOut = NULL, *archiveIn = NULL, *xlatDir = NULL;
        int findOnly = 0, ai = 1;
        if (argc > 2 && !strcmp(argv[1], "--archive")) { archiveOut = argv[2]; ai = 3; }
        else if (argc > 2 && !strcmp(argv[1], "--use-archive")) { archiveIn = argv[2]; ai = 3; }
        else if (argc > 2 && (!strcmp(argv[1], "--xlat") || !strcmp(argv[1], "--find-only") || !strcmp(argv[1], "--dump"))) {
            findOnly = strcmp(argv[1], "--xlat") != 0; xlatDir = argv[2]; ai = 3;   // --dump and --find-only never dispatch
        }
        int doDump = argc > 1 && !strcmp(argv[1], "--dump");
        for (int k = 1; k < argc; k++) if (!strcmp(argv[k], "--force")) gForce = 1;
        uint32_t N = argc > ai && argv[ai][0] != '-' ? (uint32_t)atoi(argv[ai]) : 1024;
        if (N == 0) N = 1024;

        STEP("enumerating Metal devices...");
        NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
        STEP("MTLCopyAllDevices -> %lu device(s)", (unsigned long)devs.count);
        id<MTLDevice> dev = nil;
        for (id<MTLDevice> d in devs) {
            STEP("  device: \"%s\"  registryID=0x%llx  lowPower=%d headless=%d removable=%d maxWorkingSet=%lluMB",
                 d.name.UTF8String, (unsigned long long)d.registryID, d.isLowPower, d.isHeadless, d.isRemovable,
                 (unsigned long long)(d.recommendedMaxWorkingSetSize >> 20));
            if ([d.name containsString:@"Intel"] || [d.name containsString:@"Iris"]) dev = d;
        }
        if (!dev) dev = MTLCreateSystemDefaultDevice();
        if (!dev) { STEP("FAIL: no Metal device (GPU did not present an MTLDevice — driver init failed or props hidden)"); return 2; }
        STEP("using device \"%s\" (registryID=0x%llx)", dev.name.UTF8String, (unsigned long long)dev.registryID);

        NSError *err = nil;
        STEP("compiling compute kernel (Apple stock compiler -> Gen11 ISA)...");
        MTLCompileOptions *opt = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:opt error:&err];
        if (!lib) { STEP("FAIL: compile/newLibrary: %s", err.localizedDescription.UTF8String); return 3; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"vadd"];
        if (!fn) { STEP("FAIL: no function vadd"); return 3; }
        STEP("creating compute pipeline state...");
        id<MTLComputePipelineState> pso = nil;
        if (archiveOut || archiveIn) {
            MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
            if (archiveIn) ad.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archiveIn]];
            id<MTLBinaryArchive> arc = [dev newBinaryArchiveWithDescriptor:ad error:&err];
            if (!arc) { STEP("FAIL: binary archive: %s", err.localizedDescription.UTF8String); return 6; }
            MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
            pd.computeFunction = fn;
            if (archiveOut) {
                if (![arc addComputePipelineFunctionsWithDescriptor:pd error:&err]) {
                    STEP("FAIL: archive add: %s", err.localizedDescription.UTF8String); return 6; }
                NSURL *u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archiveOut]];
                if (![arc serializeToURL:u error:&err]) {
                    STEP("FAIL: archive serialize: %s", err.localizedDescription.UTF8String); return 6; }
                STEP("archive written: %s (no GPU work dispatched)", archiveOut);
                return 0;
            }
            pd.binaryArchives = @[arc];
            pso = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err];
            if (pso) STEP("pipeline built FROM ARCHIVE %s (no compile)", archiveIn);
        } else
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { STEP("FAIL: pipeline: %s", err.localizedDescription.UTF8String); return 4; }
        STEP("pipeline ok (maxThreadsPerThreadgroup=%lu, threadExecutionWidth=%lu)",
             (unsigned long)pso.maxTotalThreadsPerThreadgroup, (unsigned long)pso.threadExecutionWidth);

        // Kernel-only compute proof: the pipeline is built, so the compiled Gen11 ISA is now resident in our
        // process's GPU-mapped memory. Find it and (unless --find-only) overwrite with the verified Gen12 bytes
        // BEFORE any dispatch. Also force the ISA to be realized first by touching a transient encoder (no commit).
        // Early (pre-encode) patch of the compiler-output/driver copies, for the real --xlat run only. The copy the
        // GPU actually reads is realized during encoding, so --find-only defers entirely to the post-encode scan.
        if (xlatDir && !findOnly) {
            STEP("pre-encode ISA patch: scanning task memory for all variants in %s...", xlatDir);
            int patched = 0, hits = patchAll(xlatDir, 1, &patched);
            STEP("pre-encode ISA patch: %d total match(es), %d overwritten", hits, patched);
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) { STEP("FAIL: no command queue"); return 5; }
        size_t bytes = (size_t)N * sizeof(float);
        id<MTLBuffer> ba = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!ba || !bb || !bo) { STEP("FAIL: buffer alloc"); return 5; }
        float *a = ba.contents, *b = bb.contents, *o = bo.contents;
        for (uint32_t i = 0; i < N; i++) { a[i] = (float)i; b[i] = (float)(2 * i); o[i] = -1.0f; }

        // Two passes on the SAME queue (same hardware context): the 2nd submit re-triggers the kernel's updateRingTail
        // so the trail captures our context's HEAD AFTER the 1st batch — if HEAD advanced past the 1st tail, the GPU
        // executed it.  NUM_PASSES submissions also let us distinguish "never runs" from "runs but writes nothing".
        NSUInteger tg = pso.threadExecutionWidth; if (tg == 0) tg = 32;
        int finalRC = 8;
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t i = 0; i < N; i++) { a[i] = (float)i; b[i] = (float)(2 * i); o[i] = -1.0f; }
            STEP("[pass %d] encoding + dispatching %u threads...", pass, N);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            __block volatile int completed = 0;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ completed = 1; }];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:ba offset:0 atIndex:0];
            [enc setBuffer:bb offset:0 atIndex:1];
            [enc setBuffer:bo offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            // After encoding, the pipeline's ISA has been realized into the command buffer's instruction heap.
            // Patch (or, for --find-only, just report) every Gen11 copy now — this is the copy the GPU will read.
            if (xlatDir) {
                STEP("[pass %d] post-encode ISA patch: scanning for all variants...", pass);
                int patched = 0, hits = patchAll(xlatDir, !findOnly, &patched);
                STEP("[pass %d] post-encode ISA patch: %d total match(es), %d overwritten", pass, hits, patched);
                if (doDump) { STEP("[pass %d] dumping dispatch state (walker + IDD)...", pass); dumpDispatchState(xlatDir); }
                if (findOnly) { STEP("find-only/dump: exiting before commit (no dispatch)"); return hits ? 0 : 1; }
                // Do NOT abort if nothing was overwritten here: the live instruction heap may be packed with no
                // room to grow, but the pre-encode patch of the compiler-output caches may already have
                // propagated into it during encoding. Proceed and let the GPU/trace be the judge.
                if (patched == 0) STEP("[pass %d] note: no post-encode copy had room; relying on pre-encode patch", pass);
            }
            // Don't block on the fence (never signals while CSB retire is incomplete): commit and poll the shared
            // output buffer for up to ~6s. This shows GPU execution independent of completion/retirement.
            STEP("[pass %d] commit + poll up to 6s...", pass);
            [cb commit];
            int settled = 0;
            for (int ms = 0; ms < 6000; ms += 50) {
                usleep(50 * 1000);
                if (completed) { settled = 1; break; }
                int changed = 1;
                for (uint32_t i = 0; i < N; i++) if (o[i] == -1.0f) { changed = 0; break; }
                if (changed) { settled = 1; break; }
            }
            const char *st = cb.status==0?"NotEnqueued":cb.status==1?"Enqueued":cb.status==2?"Committed":
                             cb.status==3?"Scheduled":cb.status==4?"Completed":cb.status==5?"Error":"?";
            STEP("[pass %d] cb.status=%ld(%s) completed=%d settled=%d GPUstart=%.6f GPUend=%.6f",
                 pass, (long)cb.status, st, completed, settled, cb.GPUStartTime, cb.GPUEndTime);
            if (cb.error) STEP("[pass %d] cb.error: %s (code %ld)", pass, cb.error.localizedDescription.UTF8String, (long)cb.error.code);
            uint32_t bad = 0, untouched = 0, firstBad = 0; float gotFirst = 0, wantFirst = 0;
            for (uint32_t i = 0; i < N; i++) {
                float want = a[i] + b[i];
                if (o[i] == -1.0f) untouched++;
                if (o[i] != want) { if (!bad) { firstBad = i; gotFirst = o[i]; wantFirst = want; } bad++; }
            }
            STEP("[pass %d] sample o[0]=%g o[1]=%g o[%u]=%g; bad=%u/%u untouched=%u (want 0,3,..)",
                 pass, o[0], o[1], N-1, o[N-1], bad, N, untouched);
            if (bad == 0) { STEP("[pass %d] PASS: GPU executed the compute kernel correctly.", pass); finalRC = 0; }
            else if (untouched == N) { STEP("[pass %d] GPU did NOT write the buffer (all sentinel).", pass); if (finalRC!=0) finalRC = 8; }
            else { STEP("[pass %d] RAN but WRONG/partial: %u bad, %u untouched (first @%u got %g want %g).", pass, bad, untouched, firstBad, gotFirst, wantFirst); if (finalRC!=0) finalRC = 7; }
        }
        STEP("done (rc=%d)", finalRC);
        return finalRC;
    }
}
