// irisxemtl (framework shakedown): runs Apple's own GPU frameworks headless on the Iris Xe, offscreen only.
//
// Every earlier test used hand-written Metal. Real apps go through Core Image and Metal Performance Shaders, which
// bring their own kernels and Apple-internal blit/clear shaders. Each mode below is one small, checked workload, so a
// hang or a new "unknown" internal shader in the kernel trail points at exactly one framework call.
//
// Modes (one per process, so a hang names the culprit):
//   --blit        fillBuffer, texture->texture copy, generateMipmaps (Apple-internal blit kernels)
//   --mps-conv    MPSImageConversion RGBA8 -> RGBA16Float
//   --mps-blur    MPSImageGaussianBlur on a black|white split
//   --mps-scale   MPSImageBilinearScale + MPSImageLanczosScale 256 -> 64 on a 4-quadrant image
//   --mps-gemm    MPSMatrixMultiplication 128x128x128 float, compared against the CPU
//   --ci          Core Image: composite + invert + clamp + blur, rendered to an MTLTexture on our queue
//   --ci-tex      Core Image from an MTLTexture: colour matrix + Lanczos scale, plus a render:toBitmap readback
//   --cs-dep      write texture -> sample it -> read() it, 3 dispatches in one command buffer (pass-to-pass sync)
//   --regread <hex reg>...  read render-engine registers through the kext probe (MI_STORE_REGISTER_MEM)
//   --rt-dep               render -> sample -> compute read, all in one command buffer
//   --mmio <hex reg>...     read registers directly over MMIO, under the kext's own forcewake (debug.irisxe_mmiord)
//   --mmiow <reg>=<val>...  write cache-control registers over MMIO (debug.irisxe_mmiowr; kext limits the ranges)
//   --mocs <bits>           program Apple's MOCS table into GLOBAL_MOCS (1) and its L3 table into LNCFCMOCS (2)
//   --trace       (with a mode) log framework function-constant values + specialized function names
//   --dump-air <dir>  compile-only: write the --cs kernels' AIR bitcode (offline translator testing)
//   --cs          our own compute kernels, one feature each (threadgroup memory, SIMD ops, half, atomics, textures)
// Exit code 0 = every check passed. The binary must be named irisxemtl (the kext's stage-2 client gate).
// Build: sh tools/irisxe_fwtest/build.sh -> build/irisxe_fwtest/irisxemtl
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <CoreImage/CoreImage.h>
#include <time.h>
#import <objc/runtime.h>
#include <sys/sysctl.h>

#define STEP(...) do { fprintf(stderr, "[irisxefw u%.3f] ", clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6); \
                       fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } while (0)

static id<MTLDevice> gDev;
static id<MTLCommandQueue> gQ;

// Seeded randomness for sizes, formats and values. Every run prints its seed; IRISXE_SEED=<n> replays that run,
// IRISXE_SEED=0 runs the original fixed values (unset: a new seed each run). splitmix64, so a seed means the same
// sequence on any machine.
static uint64_t gSeed, gRng;
static uint32_t rnd32(void) {
    uint64_t z = (gRng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}
static int rndi(int lo, int hi) { return lo + (int)(rnd32() % (uint32_t)(hi - lo + 1)); }   // uniform in [lo, hi]
// `fixed` when the seed is 0, else uniform in [lo, hi]
static int pick(int fixed, int lo, int hi) { return gSeed ? rndi(lo, hi) : fixed; }
static float pickf(float fixed, float lo, float hi) { return gSeed ? lo + (hi - lo) * (float)(rnd32() >> 8) / 16777216.f : fixed; }

// Commit and wait up to 6 s; returns 1 only if the command buffer completed without error.
static int runCB(id<MTLCommandBuffer> cb, const char *what) {
    __block volatile int done = 0;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ done = 1; }];
    [cb commit];
    for (int ms = 0; ms < 6000 && !done; ms += 20) usleep(20 * 1000);
    const char *st = cb.status==4?"Completed":cb.status==5?"Error":cb.status==3?"Scheduled":"?";
    STEP("%s: cb.status=%ld(%s) done=%d gpu=%.3fms", what, (long)cb.status, st, done,
         (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
    if (cb.error) STEP("%s: cb.error: %s", what, cb.error.localizedDescription.UTF8String);
    return cb.status == MTLCommandBufferStatusCompleted;
}

static id<MTLTexture> newTex(MTLPixelFormat fmt, uint32_t W, uint32_t H, BOOL mips, MTLTextureUsage usage) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H
                                mipmapped:mips];
    td.usage = usage;
    td.storageMode = MTLStorageModePrivate;
    return [gDev newTextureWithDescriptor:td];
}

static uint32_t bpp(MTLPixelFormat fmt) {
    return fmt == MTLPixelFormatRGBA32Float ? 16 : fmt == MTLPixelFormatRGBA16Float ? 8 : 4;
}

// CPU pixels -> private texture (level 0) through a shared staging buffer and a blit.
static int upload(id<MTLTexture> t, const void *px) {
    uint32_t W = (uint32_t)t.width, H = (uint32_t)t.height, b = bpp(t.pixelFormat);
    id<MTLBuffer> sb = [gDev newBufferWithBytes:px length:W * H * b options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:sb sourceOffset:0 sourceBytesPerRow:W * b sourceBytesPerImage:W * H * b
            sourceSize:MTLSizeMake(W, H, 1) toTexture:t destinationSlice:0 destinationLevel:0
     destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl endEncoding];
    return runCB(cb, "upload");
}

// Private texture (any level) -> NSData via a blit into a sentinel-filled shared buffer. nil if never written.
static NSData *readback(id<MTLTexture> t, uint32_t level) {
    uint32_t W = MAX(1u, (uint32_t)t.width >> level), H = MAX(1u, (uint32_t)t.height >> level), b = bpp(t.pixelFormat);
    id<MTLBuffer> rb = [gDev newBufferWithLength:W * H * b options:MTLResourceStorageModeShared];
    memset(rb.contents, 0xAB, W * H * b);
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:t sourceSlice:0 sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(W, H, 1) toBuffer:rb destinationOffset:0 destinationBytesPerRow:W * b
        destinationBytesPerImage:W * H * b];
    [bl endEncoding];
    if (!runCB(cb, "readback")) return nil;
    const uint8_t *p = (const uint8_t *)rb.contents;
    if (p[0] == 0xAB && p[1] == 0xAB && p[(W * H * b) / 2] == 0xAB && p[(W * H * b) / 2 + 1] == 0xAB) {
        STEP("readback: GPU did NOT write it (all sentinel)");
        return nil;
    }
    return [NSData dataWithBytes:p length:W * H * b];
}

static int gFails;
static void check8(const char *what, const uint8_t *px, uint32_t W, int x, int y, int r, int g, int b, int a, int tol) {
    const uint8_t *p = px + (y * W + x) * 4;
    int ok = abs(p[0] - r) <= tol && abs(p[1] - g) <= tol && abs(p[2] - b) <= tol && abs(p[3] - a) <= tol;
    if (!ok) gFails++;
    STEP("%-28s @(%3d,%3d) RGBA=%3d,%3d,%3d,%3d want %3d,%3d,%3d,%3d %s", what, x, y, p[0], p[1], p[2], p[3], r, g, b,
         a, ok ? "ok" : "MISMATCH");
}

// 4-quadrant RGBA8 test image: TL red, TR green, BL blue, BR white (seed 0), else four random opaque colours.
static uint8_t gQc[4][4] = {{255, 0, 0, 255}, {0, 255, 0, 255}, {0, 0, 255, 255}, {255, 255, 255, 255}};
static void quadColours(void) {
    for (int q = 0; q < 4 && gSeed; q++) { for (int c = 0; c < 3; c++) gQc[q][c] = (uint8_t)rndi(0, 255); gQc[q][3] = 255; }
    STEP("quadrant colours TL %d,%d,%d TR %d,%d,%d BL %d,%d,%d BR %d,%d,%d", gQc[0][0], gQc[0][1], gQc[0][2], gQc[1][0],
         gQc[1][1], gQc[1][2], gQc[2][0], gQc[2][1], gQc[2][2], gQc[3][0], gQc[3][1], gQc[3][2]);
}
static void quadrants(uint8_t *px, uint32_t W, uint32_t H) {
    for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < W; x++) memcpy(px + (y * W + x) * 4, gQc[(y >= H / 2) * 2 + (x >= W / 2)], 4);
}

static void checkQuadrants(const char *what, const uint8_t *px, uint32_t W, uint32_t H) {
    static const char *qn[4] = {"TL", "TR", "BL", "BR"};
    char nm[64];
    for (int q = 0; q < 4; q++) {
        snprintf(nm, sizeof nm, "%s %s", what, qn[q]);
        check8(nm, px, W, (q & 1) ? 3 * W / 4 : W / 4, (q & 2) ? 3 * H / 4 : H / 4, gQc[q][0], gQc[q][1], gQc[q][2], 255,
               0x18);
    }
}

static const char *kRtSrc;
// --blit: fillBuffer, a texture -> texture region copy, generateMipmaps. Seed 0: 1 MiB fill, 256x256 quadrants
// copied whole. Random: buffer size, fill range and byte; a noise texture of any size copied (sub-rect) into a
// noise-filled destination at a random origin, checked byte for byte; power-of-two mip chain with random colours.
static int runBlit(void) {
    const uint32_t N = (uint32_t)pick(1 << 20, 4096, 4 << 20) & ~3u;
    const uint32_t fo = (uint32_t)pick(4096, 0, (int)N / 2) & ~3u, fl = (uint32_t)pick((int)(N - 8192), 4, (int)(N - fo)) & ~3u;
    const uint8_t fv = (uint8_t)pick(0x5A, 0, 255), bg = fv == 0 ? 1 : 0;
    id<MTLBuffer> fb = [gDev newBufferWithLength:N options:MTLResourceStorageModeShared];
    memset(fb.contents, bg, N);
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:fb range:NSMakeRange(fo, fl) value:fv];
    [bl endEncoding];
    if (!runCB(cb, "fillBuffer")) return 4;
    const uint8_t *f = (const uint8_t *)fb.contents;
    int bad = 0;
    for (uint32_t i = 0; i < N; i++) bad += f[i] != ((i >= fo && i < fo + fl) ? fv : bg);
    STEP("fillBuffer %u bytes [%u,%u)=%#x: %d bad bytes %s", N, fo, fo + fl, fv, bad, bad ? "MISMATCH" : "ok");
    if (bad) gFails++;

    MTLTextureUsage u = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    {   // region copy
        const uint32_t SW = (uint32_t)pick(256, 1, 600), SH = (uint32_t)pick(256, 1, 600);
        const uint32_t DW = (uint32_t)pick(256, 1, 600), DH = (uint32_t)pick(256, 1, 600);
        const uint32_t cw = (uint32_t)pick(256, 1, (int)MIN(SW, DW)), ch = (uint32_t)pick(256, 1, (int)MIN(SH, DH));
        const uint32_t sx = (uint32_t)pick(0, 0, (int)(SW - cw)), sy = (uint32_t)pick(0, 0, (int)(SH - ch));
        const uint32_t dx = (uint32_t)pick(0, 0, (int)(DW - cw)), dy = (uint32_t)pick(0, 0, (int)(DH - ch));
        uint8_t *sp = malloc(SW * SH * 4), *dp = malloc(DW * DH * 4);
        if (gSeed) { for (uint32_t i = 0; i < SW * SH * 4; i++) sp[i] = (uint8_t)rnd32();
                     for (uint32_t i = 0; i < DW * DH * 4; i++) dp[i] = (uint8_t)rnd32(); }
        else { quadrants(sp, SW, SH); memset(dp, 0, DW * DH * 4); }
        id<MTLTexture> src = newTex(MTLPixelFormatRGBA8Unorm, SW, SH, NO, u), dst = newTex(MTLPixelFormatRGBA8Unorm, DW, DH, NO, u);
        if (!upload(src, sp) || !upload(dst, dp)) return 4;
        cb = [gQ commandBuffer];
        bl = [cb blitCommandEncoder];
        [bl copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(sx, sy, 0)
                 sourceSize:MTLSizeMake(cw, ch, 1) toTexture:dst destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(dx, dy, 0)];
        [bl endEncoding];
        if (!runCB(cb, "texture region copy")) return 4;
        NSData *r = readback(dst, 0);
        if (!r) return 8;
        const uint8_t *o = r.bytes;
        int bc = 0, bo = 0, first = -1;
        for (uint32_t y = 0; y < DH; y++)
            for (uint32_t x = 0; x < DW; x++) {
                bool in = x >= dx && x < dx + cw && y >= dy && y < dy + ch;
                const uint8_t *w = in ? sp + ((y - dy + sy) * SW + (x - dx + sx)) * 4 : dp + (y * DW + x) * 4;
                if (memcmp(o + (y * DW + x) * 4, w, 4)) { if (first < 0) first = (int)(y * DW + x); in ? bc++ : bo++; }
            }
        STEP("copy %ux%u@(%u,%u) of %ux%u -> (%u,%u) of %ux%u: %d bad inside, %d bad outside (first px %d) %s", cw, ch, sx, sy,
             SW, SH, dx, dy, DW, DH, bc, bo, first, bc || bo ? "MISMATCH" : "ok");
        if (bc || bo) gFails++;
        free(sp); free(dp);
    }
    // mip chain: power-of-two sides keep every level an exact 2x2 (or 2x1) box of the one above
    uint32_t W = 1u << pick(8, 3, 9), H = 1u << pick(8, 3, 9);
    if (getenv("IRISXE_MIPW")) W = (uint32_t)atoi(getenv("IRISXE_MIPW"));   // shape override (debug)
    if (getenv("IRISXE_MIPH")) H = (uint32_t)atoi(getenv("IRISXE_MIPH"));
    uint32_t levels = 1; while ((MAX(W, H) >> (levels - 1)) > 1) levels++;
    quadColours();
    uint8_t *px = malloc(W * H * 4);
    quadrants(px, W, H);
    id<MTLTexture> src = newTex(MTLPixelFormatRGBA8Unorm, W, H, NO, u);
    id<MTLTexture> mip = newTex(MTLPixelFormatRGBA8Unorm, W, H, YES, u);
    if (!upload(src, px)) return 4;
    cb = [gQ commandBuffer];
    bl = [cb blitCommandEncoder];
    [bl copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(W, H, 1) toTexture:mip destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    // IRISXE_MIPUP=1 (debug): no generateMipmaps -- blit-upload every level >= 1 with its expected box average
    // instead, so a bad level then points at the blit path rather than the mip-generation draws
    if (getenv("IRISXE_MIPUP")) {
        for (uint32_t l = 1; l < levels; l++) {
            const uint32_t w = MAX(1u, W >> l), h = MAX(1u, H >> l), bx = W / w, by = H / h;
            id<MTLBuffer> lb = [gDev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
            uint8_t *q = lb.contents;
            for (uint32_t y = 0; y < h; y++)
                for (uint32_t x = 0; x < w; x++) {
                    double fr = (double)(MIN((x + 1) * bx, W) - MIN(MAX(x * bx, W / 2), (x + 1) * bx)) / bx;
                    double fb = (double)(MIN((y + 1) * by, H) - MIN(MAX(y * by, H / 2), (y + 1) * by)) / by;
                    const double wq[4] = {(1 - fr) * (1 - fb), fr * (1 - fb), (1 - fr) * fb, fr * fb};
                    for (int c = 0; c < 4; c++) { double v = 0; for (int k = 0; k < 4; k++) v += wq[k] * gQc[k][c];
                                                  q[(y * w + x) * 4 + c] = (uint8_t)lround(v); }
                }
            [bl copyFromBuffer:lb sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:w * h * 4
                    sourceSize:MTLSizeMake(w, h, 1) toTexture:mip destinationSlice:0 destinationLevel:l
             destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    } else {
        // IRISXE_MIPPRE=1 (debug): fill levels >= 1 with 0x77 first -- a level still 0x77 afterwards was never drawn
        for (uint32_t l = 1; l < levels && getenv("IRISXE_MIPPRE"); l++) {
            const uint32_t w = MAX(1u, W >> l), h = MAX(1u, H >> l);
            id<MTLBuffer> lb = [gDev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
            memset(lb.contents, 0x77, w * h * 4);
            [bl copyFromBuffer:lb sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:w * h * 4
                    sourceSize:MTLSizeMake(w, h, 1) toTexture:mip destinationSlice:0 destinationLevel:l
             destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        if (!getenv("IRISXE_MIPRT")) [bl generateMipmapsForTexture:mip];
    }
    // IRISXE_MIPTAIL (debug): more work after generateMipmaps in the same command buffer -- "fill" a blit fill,
    // "copy" a 1-texel copy out of the last level (does the last mip draw only land once something follows it?)
    if (getenv("IRISXE_MIPTAIL")) {
        id<MTLBuffer> tb = [gDev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        if (!strcmp(getenv("IRISXE_MIPTAIL"), "copy"))
            [bl copyFromTexture:mip sourceSlice:0 sourceLevel:levels - 1 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(1, 1, 1) toBuffer:tb destinationOffset:0 destinationBytesPerRow:4
                destinationBytesPerImage:4];
        else [bl fillBuffer:tb range:NSMakeRange(0, 4096) value:1];
    }
    [bl endEncoding];
    if (!runCB(cb, "copy+generateMipmaps")) return 4;
    if (getenv("IRISXE_MIPRT")) {   // debug: draw k = l/16 into every level >= 1 with a plain render pass, report it
        NSError *err = nil;
        id<MTLLibrary> lib = [gDev newLibraryWithSource:[NSString stringWithUTF8String:kRtSrc] options:nil error:&err];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"r_vs"]; pd.fragmentFunction = [lib newFunctionWithName:@"r_fill"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> pf = [gDev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pf) { STEP("MIPRT pipeline: %s", err.localizedDescription.UTF8String); return 3; }
        for (uint32_t l = 1; l < levels; l++) {
            float k = (float)l / 16;
            id<MTLCommandBuffer> c = [gQ commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
            rp.colorAttachments[0].texture = mip; rp.colorAttachments[0].level = l;
            rp.colorAttachments[0].loadAction = MTLLoadActionLoad; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> re = [c renderCommandEncoderWithDescriptor:rp];
            [re setRenderPipelineState:pf]; [re setFragmentBytes:&k length:4 atIndex:0];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [re endEncoding];
            runCB(c, "MIPRT draw");
            NSData *d = readback(mip, l);
            const uint8_t *q = d.bytes;
            int w = (int)MAX(1u, W >> l), h = (int)MAX(1u, H >> l), nb = 0;
            for (int i = 0; d && i < w * h; i++) nb += abs(q[i * 4] - (int)lroundf(k * 255)) > 1 || abs(q[i * 4 + 1] - 64) > 1;
            STEP("MIPRT L%u %dx%d: drawn k=%.4f -> px0 %d,%d,%d,%d, %d/%d texels wrong %s", l, w, h, k, d ? q[0] : -1,
                 d ? q[1] : -1, d ? q[2] : -1, d ? q[3] : -1, nb, w * h, nb ? "MISMATCH" : "ok");
        }
        return 0;
    }
    // every texel of every level against the exact box average of the source block it covers (each level rounds
    // once, so allow 1 per level)
    int mipBad = 0;
    // IRISXE_MIPREREAD=1 (debug): read every level a second time after 100 ms (does a late write show up?)
    for (int pass = 0; pass < (getenv("IRISXE_MIPREREAD") ? 2 : 1); pass++) {
    if (pass) { usleep(100000); STEP("mip re-read after 100 ms:"); }
    for (uint32_t l = 0; l < levels; l++) {
        const uint32_t w = MAX(1u, W >> l), h = MAX(1u, H >> l), bx = W / w, by = H / h;
        NSData *d = readback(mip, l);
        if (!d) { STEP("mip L%u %ux%u: readback failed", l, w, h); mipBad++; continue; }
        const uint8_t *q = d.bytes;
        int lb = 0, fx = -1, fy = -1, got[4] = {0}, want[4] = {0};
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                // the block [x*bx, (x+1)*bx) x [y*by, (y+1)*by): fraction of it in the right / bottom half
                double fr = (double)(MIN((x + 1) * bx, W) - MIN(MAX(x * bx, W / 2), (x + 1) * bx)) / bx;
                double fb = (double)(MIN((y + 1) * by, H) - MIN(MAX(y * by, H / 2), (y + 1) * by)) / by;
                const double wq[4] = {(1 - fr) * (1 - fb), fr * (1 - fb), (1 - fr) * fb, fr * fb};
                int e[4];
                for (int c = 0; c < 4; c++) { double v = 0; for (int k = 0; k < 4; k++) v += wq[k] * gQc[k][c]; e[c] = (int)lround(v); }
                const uint8_t *g = q + (y * w + x) * 4;
                int ok = 1;
                for (int c = 0; c < 4; c++) ok &= abs(g[c] - e[c]) <= (int)l + 1;
                if (!ok && !lb++) { fx = (int)x; fy = (int)y; for (int c = 0; c < 4; c++) { got[c] = g[c]; want[c] = e[c]; } }
            }
        if (lb) STEP("mip L%u %ux%u: %d/%u texels wrong, first (%d,%d) RGBA=%d,%d,%d,%d want %d,%d,%d,%d MISMATCH", l, w, h, lb,
                     w * h, fx, fy, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
        else STEP("mip L%u %ux%u: all %u texels ok", l, w, h, w * h);
        mipBad += lb != 0;
    }
    }
    if (mipBad) gFails++;
    free(px);
    return gFails ? 1 : 0;
}

// --mipalias (debug): where do mip levels live in memory? A W x H mipmapped RGBA8 texture and a plain W x A RGBA8
// texture are placed at the SAME offset of a placement heap, so reading the plain one shows the raw 2D layout.
// Phase 1: blit-upload a distinct colour per level (the hardware's own level placement). Phase 2: level 0 solid,
// levels >= 1 prefilled with 0x77, generateMipmaps (Apple's placement). Map: digit = level colour, '.' = 0x77,
// '0' = zero, 'G' = the generated colour, '?' = other. IRISXE_MIPW/MIPH (default 8x8), IRISXE_ALIASH (default 32).
static int runMipAlias(void) {
    const uint32_t W = getenv("IRISXE_MIPW") ? (uint32_t)atoi(getenv("IRISXE_MIPW")) : 8;
    const uint32_t H = getenv("IRISXE_MIPH") ? (uint32_t)atoi(getenv("IRISXE_MIPH")) : 8;
    const uint32_t A = getenv("IRISXE_ALIASH") ? (uint32_t)atoi(getenv("IRISXE_ALIASH")) : 32;
    const uint32_t AW = getenv("IRISXE_ALIASW") ? (uint32_t)atoi(getenv("IRISXE_ALIASW")) : MAX(W, 32u);   // one Y tile = 32 px
    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                width:W height:H mipmapped:YES];
    md.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    md.storageMode = MTLStorageModePrivate;
    MTLTextureDescriptor *ad = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                width:AW height:A mipmapped:NO];
    ad.usage = md.usage; ad.storageMode = MTLStorageModePrivate;
    MTLSizeAndAlign sm = [gDev heapTextureSizeAndAlignWithDescriptor:md], sa = [gDev heapTextureSizeAndAlignWithDescriptor:ad];
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement; hd.storageMode = MTLStorageModePrivate;
    hd.size = MAX(sm.size, sa.size) + MAX(sm.align, sa.align);
    id<MTLHeap> heap = [gDev newHeapWithDescriptor:hd];
    id<MTLTexture> mip = [heap newTextureWithDescriptor:md offset:0], al = [heap newTextureWithDescriptor:ad offset:0];
    STEP("mipalias %ux%u (%lu levels, %lu B) aliased by %ux%u (%lu B)", W, H, (unsigned long)mip.mipmapLevelCount,
         (unsigned long)sm.size, AW, A, (unsigned long)sa.size);
    if (!mip || !al) return 5;
    const uint32_t L = (uint32_t)mip.mipmapLevelCount;
    uint8_t col[16][4];
    for (uint32_t l = 0; l < L; l++) { col[l][0] = (uint8_t)(16 + l * 20); col[l][1] = (uint8_t)(200 - l * 10); col[l][2] = 40; col[l][3] = 255; }
    uint8_t (*colp)[4] = col;   // blocks cannot capture arrays
    void (^show)(const char *) = ^(const char *what) {
        NSData *d = readback(al, 0);
        if (!d) { STEP("%s: alias readback failed", what); return; }
        const uint8_t *q = d.bytes;
        STEP("%s (rows of the %ux%u alias):", what, AW, A);
        for (uint32_t y = 0; y < A; y++) {
            char line[600]; uint32_t n = 0;
            for (uint32_t x = 0; x < AW && n < sizeof line - 1; x++) {
                const uint8_t *p = q + (y * AW + x) * 4;
                char c = '?';
                if (p[0] == 0x77 && p[1] == 0x77) c = '.';
                else if (!p[0] && !p[1] && !p[2] && !p[3]) c = '0';
                else if (p[0] == 90 && p[1] == 30 && p[2] == 150) c = 'G';
                else for (uint32_t l = 0; l < L; l++) if (abs(p[0] - colp[l][0]) <= 2 && abs(p[1] - colp[l][1]) <= 2) c = (char)('0' + l);
                line[n++] = c;
            }
            line[n] = 0;
            STEP("  y=%2u %s", y, line);
        }
    };
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    for (uint32_t l = 0; l < L; l++) {
        uint32_t w = MAX(1u, W >> l), h = MAX(1u, H >> l);
        id<MTLBuffer> b = [gDev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
        for (uint32_t i = 0; i < w * h; i++) memcpy((uint8_t *)b.contents + i * 4, col[l], 4);
        [bl copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:w * h * 4
                sourceSize:MTLSizeMake(w, h, 1) toTexture:mip destinationSlice:0 destinationLevel:l
         destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    [bl endEncoding];
    if (!runCB(cb, "per-level upload")) return 4;
    show("phase 1: hardware placement (digit = level)");
    cb = [gQ commandBuffer];
    bl = [cb blitCommandEncoder];
    // IRISXE_ALIASNOPRE=1: phase 2 uploads level 0 only (no 0x77 prefill of the other levels)
    for (uint32_t l = 0; l < (getenv("IRISXE_ALIASNOPRE") ? 1u : L); l++) {
        uint32_t w = MAX(1u, W >> l), h = MAX(1u, H >> l);
        id<MTLBuffer> b = [gDev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
        static const uint8_t g[4] = {90, 30, 150, 255};
        for (uint32_t i = 0; i < w * h; i++) { if (l) memset((uint8_t *)b.contents + i * 4, 0x77, 4); else memcpy((uint8_t *)b.contents + i * 4, g, 4); }
        [bl copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:w * h * 4
                sourceSize:MTLSizeMake(w, h, 1) toTexture:mip destinationSlice:0 destinationLevel:l
         destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    [bl generateMipmapsForTexture:mip];
    [bl endEncoding];
    if (!runCB(cb, "prefill + generateMipmaps")) return 4;
    show("phase 2: after generateMipmaps (G = generated colour, . = untouched prefill)");
    return 0;
}

// --mps-conv: RGBA8 -> RGBA16Float. Seed 0: 64x64 of (64,128,192,255). Random: any size, random pixels, all checked.
static int runMpsConv(void) {
    const uint32_t W = (uint32_t)pick(64, 1, 320), H = (uint32_t)pick(64, 1, 320);
    uint8_t *px = malloc(W * H * 4);
    for (uint32_t i = 0; i < W * H; i++) {
        if (gSeed) { for (int c = 0; c < 4; c++) px[i * 4 + c] = (uint8_t)rnd32(); }
        else { px[i * 4] = 64; px[i * 4 + 1] = 128; px[i * 4 + 2] = 192; px[i * 4 + 3] = 255; }
    }
    id<MTLTexture> src = newTex(MTLPixelFormatRGBA8Unorm, W, H, NO, MTLTextureUsageShaderRead);
    id<MTLTexture> dst = newTex(MTLPixelFormatRGBA16Float, W, H, NO, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    if (!upload(src, px)) return 4;
    MPSImageConversion *k = [[MPSImageConversion alloc] initWithDevice:gDev srcAlpha:MPSAlphaTypeNonPremultiplied
                             destAlpha:MPSAlphaTypeNonPremultiplied backgroundColor:nil conversionInfo:NULL];
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    [k encodeToCommandBuffer:cb sourceTexture:src destinationTexture:dst];
    if (!runCB(cb, "MPSImageConversion")) return 4;
    NSData *d = readback(dst, 0);
    if (!d) return 8;
    const __fp16 *h = (const __fp16 *)d.bytes;
    int bad = 0, first = -1;
    for (uint32_t i = 0; i < W * H; i++) {
        int ok = 1;
        for (int c = 0; c < 4; c++) ok &= fabsf((float)h[i * 4 + c] - px[i * 4 + c] / 255.f) < 0.002f;
        if (!ok && first < 0) first = (int)i;
        bad += !ok;
    }
    uint32_t sh = first < 0 ? W * H / 2 : (uint32_t)first;
    STEP("conv %ux%u: %d/%u px wrong; px#%u RGBA16F=%.4f,%.4f,%.4f,%.4f want %.4f,%.4f,%.4f,%.4f %s", W, H, bad, W * H, sh,
         (float)h[sh * 4], (float)h[sh * 4 + 1], (float)h[sh * 4 + 2], (float)h[sh * 4 + 3], px[sh * 4] / 255.f,
         px[sh * 4 + 1] / 255.f, px[sh * 4 + 2] / 255.f, px[sh * 4 + 3] / 255.f, bad ? "MISMATCH" : "ok");
    if (bad) gFails++;
    free(px);
    return gFails ? 1 : 0;
}

// --mps-blur: black left of a seam, white from it on, Gaussian sigma 3. Far sides unchanged, the seam is grey.
// Seed 0: 256x256, seam x=128, checks on row 128. Random: size, seam in the middle half, sigma 1..5, checked row.
static int runMpsBlur(void) {
    // MPS reads outside the image as transparent black (MPSImageEdgeModeZero), so every check sits > 4 sigma from the
    // image edges as well as from the seam
    const float sigma = pickf(3, 1, 5);
    const int m = gSeed ? (int)ceilf(4 * sigma) + 2 : 8;
    const uint32_t W = (uint32_t)pick(256, 200, 400), H = (uint32_t)pick(256, 2 * m + 1, 400);
    const uint32_t S = (uint32_t)pick(128, (int)W / 4, (int)(3 * W / 4)), Y = (uint32_t)pick(128, m, (int)H - 1 - m);
    const int XL = m, XR = (int)W - 1 - m;
    STEP("blur %ux%u seam x=%u sigma %.2f row %u", W, H, S, sigma, Y);
    uint8_t *px = malloc(W * H * 4);
    for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < W; x++) { uint8_t v = x >= S ? 255 : 0; uint8_t *p = px + (y * W + x) * 4;
                                            p[0] = p[1] = p[2] = v; p[3] = 255; }
    id<MTLTexture> src = newTex(MTLPixelFormatRGBA8Unorm, W, H, NO, MTLTextureUsageShaderRead);
    id<MTLTexture> dst = newTex(MTLPixelFormatRGBA8Unorm, W, H, NO, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    if (!upload(src, px)) return 4;
    MPSImageGaussianBlur *k = [[MPSImageGaussianBlur alloc] initWithDevice:gDev sigma:sigma];
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    [k encodeToCommandBuffer:cb sourceTexture:src destinationTexture:dst];
    if (!runCB(cb, "MPSImageGaussianBlur")) return 4;
    for (int rep = 0; rep < 6 && getenv("IRISXE_BLUR_REPEAT"); rep++) {   // ordering vs destination kind
        id<MTLTexture> d1;
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                    width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; td.storageMode = MTLStorageModePrivate;
        static id<MTLHeap> rheap;
        if (!rheap) { MTLHeapDescriptor *hd = [MTLHeapDescriptor new]; hd.size = 8 << 20;
                      hd.storageMode = MTLStorageModePrivate; rheap = [gDev newHeapWithDescriptor:hd]; }
        d1 = (rep & 1) ? [rheap newTextureWithDescriptor:td] : [gDev newTextureWithDescriptor:td];
        id<MTLCommandBuffer> c1 = [gQ commandBuffer];
        [[[MPSImageGaussianBlur alloc] initWithDevice:gDev sigma:0.7f] encodeToCommandBuffer:c1 sourceTexture:src
                                                                         destinationTexture:d1];
        runCB(c1, (rep & 1) ? "rep blur0.7 -> heap" : "rep blur0.7 -> standalone");
        NSData *r1 = readback(d1, 0);
        if (!r1) continue;
        const uint8_t *q = r1.bytes;
        STEP("rep %d %s: left %d,%d,%d,%d right %d,%d,%d,%d", rep, (rep & 1) ? "heap" : "standalone",
             q[((H / 2) * W + 8) * 4], q[((H / 2) * W + 8) * 4 + 1], q[((H / 2) * W + 8) * 4 + 2], q[((H / 2) * W + 8) * 4 + 3],
             q[((H / 2) * W + W - 8) * 4], q[((H / 2) * W + W - 8) * 4 + 1], q[((H / 2) * W + W - 8) * 4 + 2],
             q[((H / 2) * W + W - 8) * 4 + 3]);
    }
    {   // sigma 0.7: a small filter MPS runs in one pass (no temporary images in MTLHeaps), to split kernel vs heap
        id<MTLTexture> d1 = newTex(MTLPixelFormatRGBA8Unorm, W, H, NO, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        id<MTLCommandBuffer> c1 = [gQ commandBuffer];
        [[[MPSImageGaussianBlur alloc] initWithDevice:gDev sigma:0.7f] encodeToCommandBuffer:c1 sourceTexture:src
                                                                         destinationTexture:d1];
        if (!runCB(c1, "MPSImageGaussianBlur sigma 0.7")) return 4;
        NSData *r1 = readback(d1, 0);
        if (!r1) return 8;
        check8("blur0.7 far left black", r1.bytes, W, XL, Y, 0, 0, 0, 255, 4);
        check8("blur0.7 far right white", r1.bytes, W, XR, Y, 255, 255, 255, 255, 4);
    }
    {   // the same compute texture write (--cs k_texwrite shape) into a texture allocated from a private MTLHeap
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.size = 4 << 20; hd.storageMode = MTLStorageModePrivate;
        id<MTLHeap> heap = [gDev newHeapWithDescriptor:hd];
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                    width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> pad = [heap newTextureWithDescriptor:td];   // offset the second one inside the heap
        id<MTLTexture> ht = [heap newTextureWithDescriptor:td];
        STEP("heap %p textures %p %p", heap, pad, ht);
        if (!ht) return 5;
        id<MTLCommandBuffer> c2 = [gQ commandBuffer];
        [[[MPSImageGaussianBlur alloc] initWithDevice:gDev sigma:0.7f] encodeToCommandBuffer:c2 sourceTexture:src
                                                                         destinationTexture:ht];
        if (!runCB(c2, "blur 0.7 into heap texture")) return 4;
        NSData *r2 = readback(ht, 0);
        if (!r2) return 8;
        check8("heap blur0.7 far left black", r2.bytes, W, XL, Y, 0, 0, 0, 255, 4);
        check8("heap blur0.7 far right white", r2.bytes, W, XR, Y, 255, 255, 255, 255, 4);
    }
    NSData *d = readback(dst, 0);
    if (!d) return 8;
    const uint8_t *o = d.bytes;
    check8("blur far left black", o, W, XL, Y, 0, 0, 0, 255, 4);
    check8("blur far right white", o, W, XR, Y, 255, 255, 255, 255, 4);
    int a = o[(Y * W + S - 1) * 4], b = o[(Y * W + S) * 4];
    int ok = a > 60 && a < 128 && b > 128 && b < 196 && o[(Y * W + S - 6) * 4] < a;
    if (!ok) gFails++;
    STEP("blur seam x=%u/%u = %d/%d (want 60..128 / 128..196, rising) %s", S - 1, S, a, b, ok ? "ok" : "MISMATCH");
    free(px);
    return gFails ? 1 : 0;
}

// --mps-scale: a quadrant image scaled by bilinear and by Lanczos. Seed 0: 256x256 -> 64x64, red/green/blue/white.
// Random: source 32..512 a side, destination 16..512 a side (up or down, any aspect), random colours.
static int runMpsScale(void) {
    const uint32_t W = (uint32_t)pick(256, 32, 512), H = (uint32_t)pick(256, 32, 512);
    const uint32_t DW = (uint32_t)pick(64, 16, 512), DH = (uint32_t)pick(64, 16, 512);
    STEP("scale %ux%u -> %ux%u", W, H, DW, DH);
    quadColours();
    uint8_t *px = malloc(W * H * 4);
    quadrants(px, W, H);
    id<MTLTexture> src = newTex(MTLPixelFormatRGBA8Unorm, W, H, NO, MTLTextureUsageShaderRead);
    MTLTextureUsage u = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> bil = newTex(MTLPixelFormatRGBA8Unorm, DW, DH, NO, u), lan = newTex(MTLPixelFormatRGBA8Unorm, DW, DH, NO, u);
    if (!upload(src, px)) return 4;
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    [[[MPSImageBilinearScale alloc] initWithDevice:gDev] encodeToCommandBuffer:cb sourceTexture:src destinationTexture:bil];
    if (!runCB(cb, "MPSImageBilinearScale")) return 4;
    NSData *b = readback(bil, 0);
    if (!b) return 8;
    checkQuadrants("bilinear", b.bytes, DW, DH);  // checked before Lanczos, whose compile can abort the process
    cb = [gQ commandBuffer];
    [[[MPSImageLanczosScale alloc] initWithDevice:gDev] encodeToCommandBuffer:cb sourceTexture:src destinationTexture:lan];
    if (!runCB(cb, "MPSImageLanczosScale")) return 4;
    NSData *l = readback(lan, 0);
    if (!l) return 8;
    checkQuadrants("lanczos", l.bytes, DW, DH);
    free(px);
    return gFails ? 1 : 0;
}

// --mps-gemm: C = op(A)*op(B) in float with small integers (exact in fp32), checked element by element. Seed 0:
// 128x128x128, no transposes. Random: M, N, K 1..300, either operand transposed, entries -8..8.
static int runMpsGemm(void) {
    const NSUInteger M = (NSUInteger)pick(128, 1, 300), K = (NSUInteger)pick(128, 1, 300), N = (NSUInteger)pick(128, 1, 300);
    const BOOL tA = pick(0, 0, 1), tB = pick(0, 0, 1);
    // stored shapes: A is MxK (KxM when transposed), B is KxN (NxK when transposed)
    const NSUInteger ar = tA ? K : M, ac = tA ? M : K, br = tB ? N : K, bc = tB ? K : N;
    const NSUInteger aRB = [MPSMatrixDescriptor rowBytesFromColumns:ac dataType:MPSDataTypeFloat32];
    const NSUInteger bRB = [MPSMatrixDescriptor rowBytesFromColumns:bc dataType:MPSDataTypeFloat32];
    const NSUInteger cRB = [MPSMatrixDescriptor rowBytesFromColumns:N dataType:MPSDataTypeFloat32];
    id<MTLBuffer> A = [gDev newBufferWithLength:ar * aRB options:MTLResourceStorageModeShared];
    id<MTLBuffer> B = [gDev newBufferWithLength:br * bRB options:MTLResourceStorageModeShared];
    id<MTLBuffer> C = [gDev newBufferWithLength:M * cRB options:MTLResourceStorageModeShared];
    float *a = A.contents, *b = B.contents, *c = C.contents;
    const NSUInteger as = aRB / 4, bs = bRB / 4, cs = cRB / 4;
    for (NSUInteger i = 0; i < ar * as; i++) a[i] = gSeed ? (float)rndi(-8, 8) : (float)((int)((i * 7) % 11) - 5);
    for (NSUInteger i = 0; i < br * bs; i++) b[i] = gSeed ? (float)rndi(-8, 8) : (float)((int)((i * 5) % 13) - 6);
    for (NSUInteger i = 0; i < M * cs; i++) c[i] = -12345.f;
    MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:ar columns:ac rowBytes:aRB
                                dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:br columns:bc rowBytes:bRB
                                dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:cRB
                                dataType:MPSDataTypeFloat32];
    MPSMatrixMultiplication *k = [[MPSMatrixMultiplication alloc] initWithDevice:gDev transposeLeft:tA transposeRight:tB
                                  resultRows:M resultColumns:N interiorColumns:K alpha:1 beta:0];
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    [k encodeToCommandBuffer:cb leftMatrix:[[MPSMatrix alloc] initWithBuffer:A descriptor:dA]
                 rightMatrix:[[MPSMatrix alloc] initWithBuffer:B descriptor:dB]
                resultMatrix:[[MPSMatrix alloc] initWithBuffer:C descriptor:dC]];
    if (!runCB(cb, "MPSMatrixMultiplication")) return 4;
    int bad = 0, untouched = 0;
    for (NSUInteger i = 0; i < M; i++)
        for (NSUInteger j = 0; j < N; j++) {
            float s = 0;
            for (NSUInteger x = 0; x < K; x++) s += (tA ? a[x * as + i] : a[i * as + x]) * (tB ? b[j * bs + x] : b[x * bs + j]);
            float g = c[i * cs + j];
            untouched += g == -12345.f;
            if (g != s) { if (bad < 4) STEP("gemm C[%lu][%lu]=%g want %g", i, j, g, s); bad++; }
        }
    STEP("gemm %lux%lux%lu%s%s: %d/%lu wrong (%d untouched) %s", M, N, K, tA ? " A^T" : "", tB ? " B^T" : "", bad, M * N,
         untouched, bad ? "MISMATCH" : "ok");
    return bad ? 1 : 0;
}

static CIContext *ciContext(void) {
    CIContext *ctx = [CIContext contextWithMTLCommandQueue:gQ options:@{
        kCIContextWorkingColorSpace: [NSNull null], kCIContextOutputColorSpace: [NSNull null],
        kCIContextUseSoftwareRenderer: @NO, kCIContextCacheIntermediates: @NO}];
    STEP("CIContext %s", ctx ? ctx.description.UTF8String : "nil");
    return ctx;
}

// --ci: a square over a field, inverted, clamped, Gaussian-blurred, cropped. Seed 0: red 128x128 at (64,64) over a
// blue 256x256, radius 4 (cyan over yellow). Random: field 128..400 a side, square size and x placement (centred
// vertically, so CI's flipped y does not matter), colours from {0,255} per channel (colour-space invariant), radius 1..8.
static int runCI(void) {
    CIContext *ctx = ciContext();
    if (!ctx) return 3;
    const uint32_t W = (uint32_t)pick(256, 128, 400), H = (uint32_t)pick(256, 128, 400);
    const int r = pick(4, 1, 8), m = 3 * r + 10;   // the blur reaches ~3r; corner checks sit 4 px in
    const int sw = pick(128, 6 * r + 8, (int)W - 2 * m), sh = pick(128, 6 * r + 8, (int)H - 2 * m);
    const int x0 = pick(64, m, (int)W - m - sw), y0 = ((int)H - sh) / 2;
    int fg[3] = {255, 0, 0}, bg[3] = {0, 0, 255};
    while (gSeed) { for (int c = 0; c < 3; c++) { fg[c] = rndi(0, 1) * 255; bg[c] = rndi(0, 1) * 255; }
                    if (fg[0] != bg[0] || fg[1] != bg[1] || fg[2] != bg[2]) break; }
    int dc = fg[0] != bg[0] ? 0 : fg[1] != bg[1] ? 1 : 2;   // a channel that differs, for the seam check
    STEP("ci %ux%u square %dx%d at (%d,%d) fg %d,%d,%d bg %d,%d,%d blur r=%d", W, H, sw, sh, x0, y0, fg[0], fg[1], fg[2],
         bg[0], bg[1], bg[2], r);
    CGRect full = CGRectMake(0, 0, W, H);
    CIImage *field = [[CIImage imageWithColor:[CIColor colorWithRed:bg[0] / 255. green:bg[1] / 255. blue:bg[2] / 255.]]
                      imageByCroppingToRect:full];
    CIImage *sq = [[CIImage imageWithColor:[CIColor colorWithRed:fg[0] / 255. green:fg[1] / 255. blue:fg[2] / 255.]]
                   imageByCroppingToRect:CGRectMake(x0, y0, sw, sh)];
    CIImage *img = [[sq imageByCompositingOverImage:field] imageByApplyingFilter:@"CIColorInvert"];
    img = [[[img imageByClampingToExtent] imageByApplyingFilter:@"CIGaussianBlur" withInputParameters:@{
            kCIInputRadiusKey: @(r)}] imageByCroppingToRect:full];
    MTLTextureUsage u = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> dst = newTex(MTLPixelFormatRGBA8Unorm, W, H, NO, u);
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    [ctx render:img toMTLTexture:dst commandBuffer:cb bounds:full colorSpace:cs];
    CGColorSpaceRelease(cs);
    if (!runCB(cb, "CI render toMTLTexture")) return 4;
    NSData *d = readback(dst, 0);
    if (!d) return 8;
    const uint8_t *o = d.bytes;
    const int cy = y0 + sh / 2;
    check8("ci square centre (inverted)", o, W, x0 + sw / 2, cy, 255 - fg[0], 255 - fg[1], 255 - fg[2], 255, 0x18);
    check8("ci corner (inverted field)", o, W, 4, 4, 255 - bg[0], 255 - bg[1], 255 - bg[2], 255, 0x18);
    check8("ci far corner (inverted field)", o, W, (int)W - 5, (int)H - 5, 255 - bg[0], 255 - bg[1], 255 - bg[2], 255, 0x18);
    int e = o[(cy * W + x0) * 4 + dc];  // on the square's left edge: half field, half square
    int ok = e > 60 && e < 196;
    if (!ok) gFails++;
    STEP("ci edge x=%d channel %d = %d (want 60..196: blurred seam) %s", x0, dc, e, ok ? "ok" : "MISMATCH");
    return gFails ? 1 : 0;
}

// --ci-tex: a texture split in two colours -> CIColorMatrix permuting R, G, B -> Lanczos scale. Rendered twice: into
// our texture, and through render:toBitmap (CI's own readback path). Seed 0: 256x256 red|green, R<->G, 0.5x.
// Random: 64..400 a side, colours from {0,255} per channel, any channel permutation, scale 0.3..1.0.
static int runCITex(void) {
    CIContext *ctx = ciContext();
    if (!ctx) return 3;
    const uint32_t W = (uint32_t)pick(256, 64, 400), H = (uint32_t)pick(256, 64, 400);
    const float sc = pickf(0.5f, 0.3f, 1.0f);
    const uint32_t DW = (uint32_t)floorf(W * sc), DH = (uint32_t)floorf(H * sc);
    int L[3] = {255, 0, 0}, R[3] = {0, 255, 0}, perm[3] = {1, 0, 2};   // output channel c = input channel perm[c]
    if (gSeed) {
        for (int c = 0; c < 3; c++) { L[c] = rndi(0, 1) * 255; R[c] = rndi(0, 1) * 255; perm[c] = c; }
        for (int c = 2; c > 0; c--) { int t = rndi(0, c), x = perm[c]; perm[c] = perm[t]; perm[t] = x; }
    }
    STEP("ci-tex %ux%u -> %ux%u (scale %.3f) left %d,%d,%d right %d,%d,%d perm %d%d%d", W, H, DW, DH, sc, L[0], L[1], L[2],
         R[0], R[1], R[2], perm[0], perm[1], perm[2]);
    uint8_t *px = malloc(W * H * 4);
    for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < W; x++) { uint8_t *p = px + (y * W + x) * 4; const int *c = x < W / 2 ? L : R;
                                            p[0] = c[0]; p[1] = c[1]; p[2] = c[2]; p[3] = 255; }
    id<MTLTexture> src = newTex(MTLPixelFormatRGBA8Unorm, W, H, NO, MTLTextureUsageShaderRead);
    if (!upload(src, px)) return 4;
    CIImage *img = [CIImage imageWithMTLTexture:src options:nil];
    CIVector *vec[3];
    for (int c = 0; c < 3; c++) vec[c] = [CIVector vectorWithX:perm[c] == 0 Y:perm[c] == 1 Z:perm[c] == 2 W:0];
    img = [img imageByApplyingFilter:@"CIColorMatrix" withInputParameters:@{
            @"inputRVector": vec[0], @"inputGVector": vec[1], @"inputBVector": vec[2]}];
    img = [img imageByApplyingFilter:@"CILanczosScaleTransform" withInputParameters:@{
            kCIInputScaleKey: @(sc), kCIInputAspectRatioKey: @1}];
    CGRect out = CGRectMake(0, 0, DW, DH);
    MTLTextureUsage u = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> dst = newTex(MTLPixelFormatRGBA8Unorm, DW, DH, NO, u);
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    [ctx render:img toMTLTexture:dst commandBuffer:cb bounds:out colorSpace:cs];
    if (!runCB(cb, "CI tex render toMTLTexture")) { CGColorSpaceRelease(cs); return 4; }
    NSData *d = readback(dst, 0);
    if (!d) { CGColorSpaceRelease(cs); return 8; }
    int wl[3], wr[3];
    for (int c = 0; c < 3; c++) { wl[c] = L[perm[c]]; wr[c] = R[perm[c]]; }
    check8("ci-tex left", d.bytes, DW, DW / 4, DH / 2, wl[0], wl[1], wl[2], 255, 0x18);
    check8("ci-tex right", d.bytes, DW, 3 * DW / 4, DH / 2, wr[0], wr[1], wr[2], 255, 0x18);
    uint8_t *bm = malloc(DW * DH * 4);
    memset(bm, 0xAB, DW * DH * 4);
    [ctx render:img toBitmap:bm rowBytes:DW * 4 bounds:out format:kCIFormatRGBA8 colorSpace:nil];
    STEP("CI render:toBitmap returned");
    check8("ci-bitmap left", bm, DW, DW / 4, DH / 2, wl[0], wl[1], wl[2], 255, 0x18);
    check8("ci-bitmap right", bm, DW, 3 * DW / 4, DH / 2, wr[0], wr[1], wr[2], 255, 0x18);
    CGColorSpaceRelease(cs);
    free(bm);
    free(px);
    return gFails ? 1 : 0;
}

// --cs: one compute feature per kernel (our own Metal source -> compiler plugin -> translator), each checked
// against the CPU, to bisect framework kernels that compile but compute garbage. 1024 threads, 256 per group.
static const char *kCsSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void k_plain(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]]) { o[g] = a[g] * 2.0f + 1.0f; }\n"
    "kernel void k_tg(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]]) {\n"
    "  threadgroup float t[256]; t[l] = a[g]; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  o[g] = t[255 - l]; }\n"
    "kernel void k_tgreduce(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]]) {\n"
    "  threadgroup float t[256]; t[l] = a[g]; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  for (uint s = 128; s > 0; s >>= 1) { if (l < s) t[l] += t[l + s];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "  o[g] = t[0]; }\n"
    "kernel void k_tghalf4(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]]) {\n"
    "  threadgroup half4 t[256]; t[l] = half4(a[g], a[g] * 0.5f, 1.0f, -a[g]);\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  half4 v = t[(l + 1) & 255]; o[g] = float(v.x + v.y + v.z + v.w); }\n"
    "kernel void k_shuf(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]]) { o[g] = simd_shuffle_xor(a[g], 1u); }\n"
    "kernel void k_simdsum(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]], uint w [[threads_per_simdgroup]]) {\n"
    "  float s = simd_sum(a[g]); o[g] = s * 64.0f + float(w); }\n"
    "kernel void k_half(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]]) { half h = half(a[g]); o[g] = float(h * 0.5h + 1.0h); }\n"
    "kernel void k_int(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]]) { uint x = g * 2654435761u; o[g] = float((x / 7u) % 1000u) + float(mulhi(x, 3u)); }\n"
    "kernel void k_atomic(device atomic_uint *c [[buffer(1)]], uint g [[thread_position_in_grid]]) {\n"
    "  atomic_fetch_add_explicit(&c[g % 16], 1u, memory_order_relaxed); }\n"
    "kernel void k_texread(texture2d<float, access::read> t [[texture(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]]) { o[g] = t.read(uint2(g % 64, g / 64)).r; }\n"
    "kernel void k_texsample(texture2d<float> t [[texture(0)]], device float *o [[buffer(1)]],\n"
    "    uint g [[thread_position_in_grid]]) { constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "  float2 c = float2(float(g % 64) + 1.0f, float(g / 64) + 0.5f) / float2(64, 16);\n"
    "  o[g] = t.sample(s, c, level(0)).r; }\n"
    "struct P { float scale; float bias; uint n; float pad; float4 w; };\n"
    "kernel void k_const(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    constant P &p [[buffer(2)]], uint g [[thread_position_in_grid]]) { o[g] = a[g] * p.scale + p.bias + p.w.y; }\n"
    "kernel void k_ifconst(device const float *a [[buffer(0)]], device float *o [[buffer(1)]],\n"
    "    constant P &p [[buffer(2)]], uint g [[thread_position_in_grid]]) {\n"
    "  if (g < p.n) o[g] = a[g] * p.scale + p.bias + p.w.y; }\n"
    "kernel void k_ifsample(texture2d<float> t [[texture(0)]], device float *o [[buffer(1)]],\n"
    "    constant P &p [[buffer(2)]], uint g [[thread_position_in_grid]]) {\n"
    "  constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "  if (g < p.n) { float2 c = float2(float(g % 64) + 1.0f, float(g / 64) + 0.5f) / float2(64, 16);\n"
    "    o[g] = t.sample(s, c, level(0)).r * p.scale + p.bias; } }\n"
    "kernel void k_texwrite(texture2d<float, access::write> t [[texture(0)]], uint g [[thread_position_in_grid]]) {\n"
    "  t.write(float4(float(g % 64) / 63.0f, float(g / 64) / 15.0f, 0.5f, 1.0f), uint2(g % 64, g / 64)); }\n";

static int runCS(void) {
    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:[NSString stringWithUTF8String:kCsSrc] options:nil error:&err];
    if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
    // seed 0: 1024 threads, fixed data. Random: 1..16 groups of 256, inputs k/8 for k in -100..100 (exact in fp16, and
    // every sum stays exact in fp32), texture integers -1000..1000, constants in quarters. Texture kernels cover at
    // most the 64x16 texture.
    const NSUInteger N = 256 * (NSUInteger)pick(4, 1, 16), NT = MIN(N, 1024u);
    id<MTLBuffer> A = [gDev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> O = [gDev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
    float *a = A.contents, *o = O.contents;
    for (NSUInteger i = 0; i < N; i++) a[i] = gSeed ? (float)rndi(-100, 100) / 8.0f : (float)((i * 37) % 101) / 8.0f;
    // 64x16 R32Float texture holding x + 100*y (texread / texsample) and a 64x16 RGBA8 write target
    float *tp = malloc(64 * 16 * 4);
    for (int i = 0; i < 64 * 16; i++) tp[i] = gSeed ? (float)rndi(-1000, 1000) : (float)(i % 64) + 100.0f * (float)(i / 64);
    id<MTLTexture> tex = newTex(MTLPixelFormatR32Float, 64, 16, NO, MTLTextureUsageShaderRead);
    if (!upload(tex, tp)) return 4;
    id<MTLTexture> wt = newTex(MTLPixelFormatRGBA8Unorm, 64, 16, NO, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    struct { float scale, bias; uint32_t n; float pad; float w[4]; } prm = {3.0f, 0.25f, 1000, 0, {0, 2.0f, 0, 0}};
    if (gSeed) { prm.scale = rndi(-16, 16) / 4.0f; prm.bias = rndi(-16, 16) / 4.0f; prm.n = (uint32_t)rndi(0, (int)N);
                 prm.w[1] = rndi(-16, 16) / 4.0f; }
    STEP("cs: %lu threads (texture kernels %lu), scale %g bias %g n %u w.y %g", N, NT, prm.scale, prm.bias, prm.n, prm.w[1]);
    id<MTLBuffer> PB = [gDev newBufferWithBytes:&prm length:sizeof prm options:MTLResourceStorageModeShared];
    const char *names[] = {"k_plain", "k_tg", "k_tgreduce", "k_tghalf4", "k_shuf", "k_simdsum", "k_half", "k_int",
                           "k_atomic", "k_texread", "k_texsample", "k_texwrite", "k_const", "k_ifconst",
                           "k_ifsample"};
    int failed = 0;
    for (size_t n = 0; n < sizeof names / sizeof names[0]; n++) {
        const char *nm = names[n];
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
        id<MTLComputePipelineState> ps = [gDev newComputePipelineStateWithFunction:fn error:&err];
        if (!ps) { STEP("%-12s FAIL pipeline: %s", nm, err.localizedDescription.UTF8String); failed++; continue; }
        for (NSUInteger i = 0; i < N; i++) o[i] = -777.f;
        id<MTLCommandBuffer> cb = [gQ commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ps];
        [e setBuffer:A offset:0 atIndex:0];
        [e setBuffer:O offset:0 atIndex:1];
        [e setBuffer:PB offset:0 atIndex:2];
        [e setTexture:(!strcmp(nm, "k_texwrite") ? wt : tex) atIndex:0];
        if (!strcmp(nm, "k_atomic")) memset(o, 0, N * 4);
        const bool texK = !strncmp(nm, "k_tex", 5) || !strcmp(nm, "k_ifsample");
        const NSUInteger n = texK ? NT : N;
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        if (!runCB(cb, nm)) { failed++; continue; }
        int bad = 0, first = -1;
        float got0 = 0, want0 = 0;
        int simdW = 0;
        NSData *wd = !strcmp(nm, "k_texwrite") ? readback(wt, 0) : nil;
        for (NSUInteger g = 0; g < n; g++) {
            NSUInteger l = g % 256, base = g - l;
            float w = 0, got = o[g];
            if (!strcmp(nm, "k_plain")) w = a[g] * 2 + 1;
            else if (!strcmp(nm, "k_tg")) w = a[base + 255 - l];
            else if (!strcmp(nm, "k_tgreduce")) { for (int k = 0; k < 256; k++) w += a[base + k]; }
            else if (!strcmp(nm, "k_tghalf4")) { float v = a[base + ((l + 1) & 255)]; w = (float)((__fp16)v + (__fp16)(v * 0.5f) + (__fp16)1.0f + (__fp16)(-v)); }
            else if (!strcmp(nm, "k_shuf")) w = a[g ^ 1];
            else if (!strcmp(nm, "k_simdsum")) {
                if (!simdW)  // the width whose expected value matches lane 0 (s*64 + w is not separable)
                    for (int cw = 8; cw <= 32 && !simdW; cw *= 2) { float t = 0; for (int k = 0; k < cw; k++) t += a[k];
                                                                    if (o[0] == t * 64 + cw) simdW = cw; }
                if (!simdW) simdW = 16;
                NSUInteger s0 = g - g % simdW; for (int k = 0; k < simdW; k++) w += a[s0 + k];
                w = w * 64 + simdW;
            }
            else if (!strcmp(nm, "k_half")) w = (float)((__fp16)a[g] * (__fp16)0.5f + (__fp16)1.0f);
            else if (!strcmp(nm, "k_int")) { uint32_t x = (uint32_t)g * 2654435761u; w = (float)((x / 7u) % 1000u) + (float)(uint32_t)(((uint64_t)x * 3u) >> 32); }
            else if (!strcmp(nm, "k_atomic")) { if (g >= 16) break; w = (float)(N / 16); got = (float)((uint32_t *)o)[g]; }
            else if (!strcmp(nm, "k_texread")) w = tp[g];
            // linear filter halfway between texel x and x+1 (clamped at the right edge)
            else if (!strcmp(nm, "k_texsample")) w = (g % 64) < 63 ? (tp[g] + tp[g + 1]) * 0.5f : tp[g];
            else if (!strcmp(nm, "k_const")) w = a[g] * prm.scale + prm.bias + prm.w[1];
            else if (!strcmp(nm, "k_ifconst")) w = g < prm.n ? a[g] * prm.scale + prm.bias + prm.w[1] : -777.f;
            else if (!strcmp(nm, "k_ifsample"))
                w = g < prm.n ? ((g % 64) < 63 ? (tp[g] + tp[g + 1]) * 0.5f : tp[g]) * prm.scale + prm.bias : -777.f;
            else if (!strcmp(nm, "k_texwrite")) {
                if (!wd) { bad = (int)N; break; }
                const uint8_t *p = (const uint8_t *)wd.bytes + g * 4;
                int wr = (int)lroundf((float)(g % 64) / 63.0f * 255), wg = (int)lroundf((float)(g / 64) / 15.0f * 255);
                got = (float)(p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24);
                w = (float)(wr | wg << 8 | 128 << 16 | 255u << 24);
                if (abs(p[0] - wr) <= 1 && abs(p[1] - wg) <= 1 && abs(p[2] - 128) <= 1 && p[3] == 255) got = w;
            }
            int ok = fabsf(got - w) <= fmaxf(1e-3f, fabsf(w) * 1e-3f);
            if (!ok) { if (first < 0) { first = (int)g; got0 = got; want0 = w; } bad++; }
        }
        if (bad) failed++;
        if (bad) STEP("%-12s MISMATCH %d bad, first g=%d got %g want %g%s", nm, bad, first, got0, want0,
                      simdW ? " (simd width from kernel)" : "");
        else STEP("%-12s ok%s", nm, simdW ? [[NSString stringWithFormat:@" (simd%d)", simdW] UTF8String] : "");
    }
    free(tp);
    return failed ? 1 : 0;
}

// --trace (with any mode): log every function-constant value a framework sets and every specialized function it
// creates (name, constants' description), so a framework kernel can be rebuilt offline with
// build/airc/airc --fc i=v,... from its library's AIR (tools/metallib.py extract).
static IMP gOrigSetPso, gOrigDescName, gOrigSetIdx, gOrigSetName, gOrigSetRange, gOrigNewFn, gOrigNewFnCH;
static void tSetIdx(id self, SEL _cmd, const void *v, MTLDataType t, NSUInteger i) {
    STEP("TRACE fc[%lu] type=%lu bytes=%08x", (unsigned long)i, (unsigned long)t, v ? *(const uint32_t *)v : 0);
    ((void (*)(id, SEL, const void *, MTLDataType, NSUInteger))gOrigSetIdx)(self, _cmd, v, t, i);
}
static void tSetName(id self, SEL _cmd, const void *v, MTLDataType t, NSString *n) {
    STEP("TRACE fc[%s] type=%lu bytes=%08x", n.UTF8String, (unsigned long)t, v ? *(const uint32_t *)v : 0);
    ((void (*)(id, SEL, const void *, MTLDataType, NSString *))gOrigSetName)(self, _cmd, v, t, n);
}
static void tSetRange(id self, SEL _cmd, const void *v, MTLDataType t, NSRange r) {
    for (NSUInteger k = 0; k < r.length && k < 64; k++)
        STEP("TRACE fc[%lu] type=%lu bytes=%08x (range)", (unsigned long)(r.location + k), (unsigned long)t,
             ((const uint32_t *)v)[k]);
    ((void (*)(id, SEL, const void *, MTLDataType, NSRange))gOrigSetRange)(self, _cmd, v, t, r);
}
static id tNewFn(id self, SEL _cmd, NSString *n, MTLFunctionConstantValues *cv, NSError **e) {
    STEP("TRACE newFunction %s constants=%s", n.UTF8String, cv.description.UTF8String);
    return ((id (*)(id, SEL, NSString *, MTLFunctionConstantValues *, NSError **))gOrigNewFn)(self, _cmd, n, cv, e);
}
static void tNewFnCH(id self, SEL _cmd, NSString *n, MTLFunctionConstantValues *cv, id ch) {
    STEP("TRACE newFunction(async) %s constants=%s", n.UTF8String, cv.description.UTF8String);
    ((void (*)(id, SEL, NSString *, MTLFunctionConstantValues *, id))gOrigNewFnCH)(self, _cmd, n, cv, ch);
}
static void tDescName(id self, SEL _cmd, NSString *n) {
    STEP("TRACE functionDescriptor.name = %s", n.UTF8String);
    ((void (*)(id, SEL, NSString *))gOrigDescName)(self, _cmd, n);
}
static void tSetPso(id self, SEL _cmd, id pso) {
    NSString *fn = [pso respondsToSelector:@selector(functionName)] ? [pso performSelector:@selector(functionName)] : nil;
    STEP("TRACE dispatch pso=%p fn=%s label=%s", pso, fn ? fn.description.UTF8String : "?",
         [pso label] ? [pso label].UTF8String : "-");
    ((void (*)(id, SEL, id))gOrigSetPso)(self, _cmd, pso);
}
static void installTrace(void) {
    Class cv = NSClassFromString(@"MTLFunctionConstantValuesInternal"), lib = NSClassFromString(@"_MTLLibrary");
    Method m;
    if ((m = class_getInstanceMethod(cv, @selector(setConstantValue:type:atIndex:)))) gOrigSetIdx = method_setImplementation(m, (IMP)tSetIdx);
    if ((m = class_getInstanceMethod(cv, @selector(setConstantValue:type:withName:)))) gOrigSetName = method_setImplementation(m, (IMP)tSetName);
    if ((m = class_getInstanceMethod(cv, @selector(setConstantValues:type:withRange:)))) gOrigSetRange = method_setImplementation(m, (IMP)tSetRange);
    if ((m = class_getInstanceMethod(lib, @selector(newFunctionWithName:constantValues:error:)))) gOrigNewFn = method_setImplementation(m, (IMP)tNewFn);
    if ((m = class_getInstanceMethod(lib, @selector(newFunctionWithName:constantValues:completionHandler:)))) gOrigNewFnCH = method_setImplementation(m, (IMP)tNewFnCH);
    {
        id<MTLCommandBuffer> cb = [[gDev newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        Class ec = [(id)e class];
        [e endEncoding];
        if ((m = class_getInstanceMethod(ec, @selector(setComputePipelineState:))))
            gOrigSetPso = method_setImplementation(m, (IMP)tSetPso);
        STEP("trace hooks: setPso=%d (%s)", !!gOrigSetPso, class_getName(ec));
    }
    Class fd = [[MTLFunctionDescriptor functionDescriptor] class];
    if ((m = class_getInstanceMethod(fd, @selector(setName:)))) gOrigDescName = method_setImplementation(m, (IMP)tDescName);
    STEP("trace hooks: descName=%d (%s)", !!gOrigDescName, class_getName(fd));
    STEP("trace hooks: setIdx=%d setName=%d setRange=%d newFn=%d newFnCH=%d", !!gOrigSetIdx, !!gOrigSetName,
         !!gOrigSetRange, !!gOrigNewFn, !!gOrigNewFnCH);
}

// --cs-dep: the MPS multi-pass shape with our own kernels -- dispatch 1 writes a texture (typed write), dispatch 2
// samples it, dispatch 3 reads it with read() -- all in ONE command buffer, into fresh textures each round, values
// changing per round (so stale memory from an earlier round cannot pass). A missing write->read sync between
// compute dispatches shows up as round-dependent garbage.
static const char *kDepSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void d_write(texture2d<float, access::write> t [[texture(0)]], constant float &k [[buffer(0)]],\n"
    "    uint2 g [[thread_position_in_grid]]) { t.write(float4(k, float(g.x) / 63.0f, 0.5f, 1.0f), g); }\n"
    "constant float kFc [[function_constant(0)]];\n"
    "kernel void d_writefc(texture2d<float, access::write> t [[texture(0)]],\n"
    "    uint2 g [[thread_position_in_grid]]) { t.write(float4(kFc, float(g.x) / 63.0f, 0.5f, 1.0f), g); }\n"
    "kernel void d_sample(texture2d<float> t [[texture(0)]], device float *o [[buffer(1)]],\n"
    "    uint2 g [[thread_position_in_grid]]) { constexpr sampler s(filter::nearest); uint w = t.get_width();\n"
    "  o[g.y * w + g.x] = t.sample(s, (float2(g) + 0.5f) / float2(w, t.get_height()), level(0)).r; }\n"
    "kernel void d_writec(texture2d<float, access::write> t [[texture(0)]], constant float &k [[buffer(0)]],\n"
    "    device atomic_uint *c [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
    "  t.write(float4(k, float(g.x) / 63.0f, 0.5f, 1.0f), g);\n"
    "  atomic_fetch_add_explicit(c, 1u, memory_order_relaxed); }\n"
    "kernel void d_readc(texture2d<float, access::read> t [[texture(0)]], device float *o [[buffer(1)]],\n"
    "    device atomic_uint *c [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
    "  uint seen = atomic_load_explicit(c, memory_order_relaxed);\n"
    "  o[4096 + g.y * 64 + g.x] = t.read(g).r; o[8192 + g.y * 64 + g.x] = float(seen); }\n"
    "kernel void d_evict(device float4 *big [[buffer(3)]], uint g [[thread_position_in_grid]]) {\n"
    "  big[g] = float4(float(g)); }\n"
    "kernel void d_spin(device float *o [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
    "  float x = float(g.x); for (int i = 0; i < 20000; i++) x = x * 0.999f + 1.0f; o[8192 + g.y * 64 + g.x] = x; }\n"
    "kernel void d_read(texture2d<float, access::read> t [[texture(0)]], device float *o [[buffer(1)]],\n"
    "    uint2 g [[thread_position_in_grid]]) { o[4096 + g.y * t.get_width() + g.x] = t.read(g).r; }\n";


// --rt-dep: render -> later pass in the SAME command buffer. Per round: render pass A draws k into RT (full-screen
// triangle), render pass B samples RT into RT2 (value * 0.5), then one compute dispatch reads both with texture.read.
// Fresh private textures each round. Catches render-target writes that the next pass does not see. Seed 0: 64x64
// RGBA8, k = 1/8, 2/8, .. for 4 rounds. Random: size (up to 4096 texels), colour format, k per round, 4..10 rounds.
static const char *kRtSrc =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "struct V { float4 p [[position]]; };\n"
    "vertex V r_vs(uint i [[vertex_id]]) { V v; float2 q = float2((i << 1) & 2, i & 2); v.p = float4(q * 2 - 1, 0, 1); return v; }\n"
    "fragment float4 r_fill(constant float &k [[buffer(0)]]) { return float4(k, 0.25, 0.5, 1); }\n"
    "fragment float4 r_samp(V in [[stage_in]], texture2d<float> t [[texture(0)]]) {\n"
    "  constexpr sampler s(filter::nearest);\n"
    "  return float4(t.sample(s, in.p.xy / float2(t.get_width(), t.get_height())).r * 0.5, 0, 0, 1); }\n"
    "kernel void r_read(texture2d<float, access::read> a [[texture(0)]], texture2d<float, access::read> b [[texture(1)]],\n"
    "    device float *o [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {\n"
    "  uint w = a.get_width(); o[g.y * w + g.x] = a.read(g).r; o[4096 + g.y * w + g.x] = b.read(g).r; }\n";
static int runRtDep(void) {
    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:[NSString stringWithUTF8String:kRtSrc] options:nil error:&err];
    if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
    static const MTLPixelFormat kFmts[] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm, MTLPixelFormatRGBA16Float,
                                           MTLPixelFormatR32Float};
    static const char *kFmtN[] = {"RGBA8Unorm", "BGRA8Unorm", "RGBA16Float", "R32Float"};
    const int fi = pick(0, 0, 3);
    const MTLPixelFormat tf = kFmts[fi];
    const uint32_t TW = (uint32_t)pick(64, 1, 128), TH = (uint32_t)pick(64, 1, (int)MIN(128u, 4096 / TW));
    const int rounds = pick(4, 4, 10);
    STEP("rt-dep: %ux%u %s, %d rounds", TW, TH, kFmtN[fi], rounds);
    float (^quant)(float) = ^float(float v) {
        return tf == MTLPixelFormatRGBA8Unorm || tf == MTLPixelFormatBGRA8Unorm ? roundf(v * 255) / 255
             : tf == MTLPixelFormatRGBA16Float ? (float)(__fp16)v : v;
    };
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"r_vs"];
    pd.colorAttachments[0].pixelFormat = tf;
    pd.fragmentFunction = [lib newFunctionWithName:@"r_fill"];
    id<MTLRenderPipelineState> pf = [gDev newRenderPipelineStateWithDescriptor:pd error:&err];
    pd.fragmentFunction = [lib newFunctionWithName:@"r_samp"];
    id<MTLRenderPipelineState> psm = [gDev newRenderPipelineStateWithDescriptor:pd error:&err];
    id<MTLComputePipelineState> pr = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"r_read"] error:&err];
    if (!pf || !psm || !pr) { STEP("FAIL: pipelines: %s", err.localizedDescription.UTF8String); return 3; }
    id<MTLBuffer> O = [gDev newBufferWithLength:8192 * 4 options:MTLResourceStorageModeShared];
    int bad = 0;
    float k = 0;
    for (int round = 0; round < rounds; round++) {
        k = gSeed ? fmodf(k + pickf(0, 0.05f, 0.95f), 1.0f) : (float)(round + 1) / 8.0f;
        MTLTextureUsage u = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> rt = newTex(tf, TW, TH, NO, u), rt2 = newTex(tf, TW, TH, NO, u);
        for (int i = 0; i < 8192; i++) ((float *)O.contents)[i] = -1;
        id<MTLCommandBuffer> cb = [gQ commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
        rp.colorAttachments[0].texture = rt; rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:pf]; [re setFragmentBytes:&k length:4 atIndex:0];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [re endEncoding];
        // IRISXE_RT: which passes run after pass A -- "bc" (default) sample pass B + compute read, "b" only B,
        // "c" only the compute read (RT2 then stays unwritten), "" (IRISXE_RT=a) nothing
        const char *rm = getenv("IRISXE_RT") ? getenv("IRISXE_RT") : "bc";
        if (strchr(rm, 'b')) {
            rp.colorAttachments[0].texture = rt2;
            re = [cb renderCommandEncoderWithDescriptor:rp];
            [re setRenderPipelineState:psm]; [re setFragmentTexture:rt atIndex:0];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [re endEncoding];
        }
        if (strchr(rm, 'c')) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pr]; [e setTexture:rt atIndex:0]; [e setTexture:rt2 atIndex:1]; [e setBuffer:O offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(TW, TH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [e endEncoding];
        }
        if (!runCB(cb, "render->sample->compute read")) return 4;
        const float *o = O.contents;
        float wa = quant(k), wb = quant(wa * 0.5f);
        int ba = 0, bb = 0;
        // 1.5 unorm8 steps: wa * 0.5 can land exactly halfway between two steps, and the hardware's tie rounding is
        // not ours (seen: 73.5/255 -> 73)
        const float tol = 1.5f / 255;
        for (uint32_t i = 0; i < TW * TH; i++) { ba += fabsf(o[i] - wa) > tol; bb += fabsf(o[4096 + i] - wb) > tol; }
        STEP("round %d k=%.3f: RT (render->compute) bad %d/%u (px0 %.3f), RT2 (render->sample->render->compute) bad %d/%u (px0 %.3f, want %.3f) %s",
             round, k, ba, TW * TH, o[0], bb, TW * TH, o[4096], wb, ba || bb ? "MISMATCH" : "ok");
        bad += ba || bb;
    }
    return bad ? 1 : 0;
}
static void setK(const char *nm, uint32_t v);
static int twoDispatches(void);
static uint32_t regRead(uint32_t reg);

static int runCsDep(void) {
    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:[NSString stringWithUTF8String:kDepSrc] options:nil error:&err];
    if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
    id<MTLComputePipelineState> pw = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"d_write"] error:&err];
    id<MTLComputePipelineState> ps = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"d_sample"] error:&err];
    id<MTLComputePipelineState> pr = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"d_read"] error:&err];
    id<MTLComputePipelineState> pspin = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"d_spin"] error:&err];
    if (!pw || !ps || !pr || !pspin) { STEP("FAIL: pipelines"); return 3; }
    id<MTLBuffer> O = [gDev newBufferWithLength:12288 * 4 options:MTLResourceStorageModeShared];
    if (getenv("IRISXE_LRI")) {   // "reg=val": load it (kext LRI after our first walker), then show it read back
        uint32_t reg = (uint32_t)strtoul(getenv("IRISXE_LRI"), NULL, 16);
        const char *eq = strchr(getenv("IRISXE_LRI"), '=');
        uint32_t val = eq ? (uint32_t)strtoul(eq + 1, NULL, 16) : 0;
        uint32_t before = regRead(reg);
        // same batch: the kext puts the LRI after walker 1 and the SRM after walker 2
        setK("debug.irisxe_lrival", val); setK("debug.irisxe_lrireg", reg);
        uint32_t same = regRead(reg);
        setK("debug.irisxe_lrireg", 0);
        STEP("LRI %05x: before %08x, wrote %08x, same batch %08x, next batch %08x", reg, before, val, same, regRead(reg));
    }
    if (getenv("IRISXE_CTXW")) {   // "reg=val[,reg=val..]": MMIO-write while OUR context runs a long kernel, so the
        // value lands in this process's context image (per-context registers, e.g. HDC_MODE e5f4, are restored from it)
        id<MTLBuffer> big = [gDev newBufferWithLength:1024 * 1024 * 4 * 3 options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> (^spin)(void) = ^{   // ~80 ms of our context on the GPU
            id<MTLCommandBuffer> c = [gQ commandBuffer];
            id<MTLComputeCommandEncoder> x = [c computeCommandEncoder];
            [x setComputePipelineState:pspin]; [x setBuffer:big offset:0 atIndex:1];
            [x dispatchThreads:MTLSizeMake(1024, 1024, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [x endEncoding];
            [c commit];
            usleep(20000);
            return c;
        };
        id<MTLCommandBuffer> cb = spin();
        char spec[256]; strlcpy(spec, getenv("IRISXE_CTXW"), sizeof spec);
        for (char *it = strtok(spec, ","); it; it = strtok(NULL, ",")) {
            uint32_t reg = (uint32_t)strtoul(it, NULL, 16), v = 0, rb = 0; size_t n = sizeof rb;
            const char *eq = strchr(it, '='); v = eq ? (uint32_t)strtoul(eq + 1, NULL, 16) : 0;
            int st = (int)cb.status;
            int r1 = sysctlbyname("debug.irisxe_mmioval", NULL, NULL, &v, sizeof v);
            int r2 = sysctlbyname("debug.irisxe_mmiowr", NULL, NULL, &reg, sizeof reg);
            sysctlbyname("debug.irisxe_mmioval", &rb, &n, NULL, 0);
            STEP("CTXW %05x = %08x while cb status %d -> reads %08x%s", reg, v, st, rb, r1 || r2 ? " (sysctl FAILED)" : "");
        }
        [cb waitUntilCompleted];
        STEP("CTXW spin cb: status %d gpu %.3f ms", (int)cb.status, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
        usleep(200000);   // idle (other contexts / RC6), then: does our context restore the value?
        cb = spin();
        strlcpy(spec, getenv("IRISXE_CTXW"), sizeof spec);
        for (char *it = strtok(spec, ","); it; it = strtok(NULL, ",")) {
            uint32_t reg = (uint32_t)strtoul(it, NULL, 16), rb = 0; size_t n = sizeof rb;
            sysctlbyname("debug.irisxe_mmiord", NULL, NULL, &reg, sizeof reg);
            sysctlbyname("debug.irisxe_mmioval", &rb, &n, NULL, 0);
            STEP("CTXW %05x in a later cb of this context (status %d): %08x", reg, (int)cb.status, rb);
        }
        [cb waitUntilCompleted];
    }
    if (getenv("IRISXE_DEP") && !strcmp(getenv("IRISXE_DEP"), "buf")) {
        // buffers only: dispatch 1 writes k into a buffer (shared or, IRISXE_BUF=private, GPU-private), dispatch 2
        // copies it into the shared output buffer -- one command buffer, no textures at all
        id<MTLLibrary> bl = [gDev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void bw(device float *b [[buffer(0)]], constant float &k [[buffer(1)]], uint g [[thread_position_in_grid]]) { b[g] = k + float(g); }\n"
            "kernel void bc(device const float *b [[buffer(0)]], device float *o [[buffer(1)]], uint g [[thread_position_in_grid]]) { o[g] = b[g]; }\n"
            options:nil error:&err];
        id<MTLComputePipelineState> pbw = [gDev newComputePipelineStateWithFunction:[bl newFunctionWithName:@"bw"] error:&err];
        id<MTLComputePipelineState> pbc = [gDev newComputePipelineStateWithFunction:[bl newFunctionWithName:@"bc"] error:&err];
        bool priv = getenv("IRISXE_BUF") && !strcmp(getenv("IRISXE_BUF"), "private");
        id<MTLBuffer> B = [gDev newBufferWithLength:4096 * 4 options:priv ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared];
        int bad = 0;
        for (int round = 0; round < 6; round++) {
            float k = (float)(round + 1) * 10000.0f, *o = O.contents;
            for (int i = 0; i < 4096; i++) o[i] = -1;
            id<MTLCommandBuffer> cb = [gQ commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pbw]; [e setBuffer:B offset:0 atIndex:0]; [e setBytes:&k length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e setComputePipelineState:pbc]; [e setBuffer:O offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e endEncoding];
            if (!runCB(cb, "buf write->copy")) return 4;
            int bb = 0;
            for (int i = 0; i < 4096; i++) bb += o[i] != k + (float)i;
            STEP("round %d (%s buffer): copy bad %d/4096 (o[0]=%g want %g) %s", round, priv ? "private" : "shared", bb, o[0],
                 k, bb ? "MISMATCH" : "ok");
            bad += bb;
        }
        return bad ? 1 : 0;
    }
    if (getenv("IRISXE_DEP") && !strcmp(getenv("IRISXE_DEP"), "counter")) {
        // ordering probe: the write kernel bumps an atomic counter after each texel; the read kernel records the
        // counter it sees. seen < 4096 => the read walker started before the write walker finished (overlap).
        id<MTLComputePipelineState> pwc = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"d_writec"] error:&err];
        id<MTLComputePipelineState> prc = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"d_readc"] error:&err];
        if (!pwc || !prc) { STEP("FAIL: counter pipelines"); return 3; }
        id<MTLBuffer> C = [gDev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        int bad = 0;
        for (int round = 0; round < 6; round++) {
            float k = (float)(round + 1) / 8.0f, want = roundf(k * 255) / 255;
            memset(C.contents, 0, 64);
            float *o = O.contents;
            for (int i = 0; i < 12288; i++) o[i] = -1;
            // IRISXE_TEX: "" private texture | "pfv" + PixelFormatView usage (no lossless compression) |
            // "linear" a texture over a shared MTLBuffer (linear, never compressed)
            const char *tm = getenv("IRISXE_TEX") ? getenv("IRISXE_TEX") : "";
            MTLTextureUsage tu = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            id<MTLTexture> t;
            if (!strcmp(tm, "linear") || !strcmp(tm, "privlinear")) {   // privlinear: linear, but GPU-private memory
                static id<MTLBuffer> lb;
                bool priv = !strcmp(tm, "privlinear");
                if (!lb) lb = [gDev newBufferWithLength:64 * 256 options:priv ? MTLResourceStorageModePrivate
                                                                              : MTLResourceStorageModeShared];
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                            width:64 height:64 mipmapped:NO];
                td.usage = tu; td.storageMode = priv ? MTLStorageModePrivate : MTLStorageModeShared;
                t = [lb newTextureWithDescriptor:td offset:0 bytesPerRow:256];
            } else {
                t = newTex(MTLPixelFormatRGBA8Unorm, 64, 64, NO, tu | (!strcmp(tm, "pfv") ? MTLTextureUsagePixelFormatView : 0));
            }
            if (!t) { STEP("FAIL: texture (%s)", tm); return 5; }
            id<MTLCommandBuffer> cb = [gQ commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pwc]; [e setTexture:t atIndex:0]; [e setBytes:&k length:4 atIndex:0];
            [e setBuffer:C offset:0 atIndex:2];
            [e dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e setComputePipelineState:prc]; [e setBuffer:O offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
            if (!runCB(cb, "writec->readc")) return 4;
            NSData *tex = readback(t, 0);   // the texture itself, afterwards, in its own command buffer
            int br = 0, tb = 0; float smin = 1e9f, smax = -1;
            for (int i = 0; i < 4096; i++) {
                br += fabsf(o[4096 + i] - want) > 0.002f;
                smin = fminf(smin, o[8192 + i]); smax = fmaxf(smax, o[8192 + i]);
                if (tex) tb += abs(((const uint8_t *)tex.bytes)[i * 4] - (int)lroundf(k * 255)) > 1;
            }
            STEP("round %d: read() bad %d/4096 | counter seen by reads min %.0f max %.0f (final %u) | texture afterwards bad %d %s",
                 round, br, smin, smax, *(uint32_t *)C.contents, tb, br ? "MISMATCH" : "ok");
            bad += br;
        }
        return bad ? 1 : 0;
    }
    // Random (default mode, cbnowait, barrier, enc, cb): texture up to 128 a side and 4096 texels, pixel format,
    // threadgroup shape, k per round (always >= 0.05 away from the last one, so a stale read shows), 4..12 rounds.
    // The other modes keep the fixed 64x64 RGBA8 shape their extra checks assume.
    const char *mode0 = getenv("IRISXE_DEP") ? getenv("IRISXE_DEP") : "";
    const bool rshape = gSeed && !getenv("IRISXE_KEEP") && (!*mode0 || !strcmp(mode0, "cbnowait") ||
                        !strcmp(mode0, "barrier") || !strcmp(mode0, "enc") || !strcmp(mode0, "cb"));
    static const MTLPixelFormat kFmts[] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA16Float, MTLPixelFormatR32Float,
                                           MTLPixelFormatRGBA32Float};
    static const char *kFmtN[] = {"RGBA8Unorm", "RGBA16Float", "R32Float", "RGBA32Float"};
    static const int kTg[][2] = {{8, 8}, {4, 4}, {16, 16}, {32, 1}, {1, 32}, {16, 4}, {3, 5}, {64, 4}};
    const int fi = rshape ? rndi(0, 3) : 0, ti = rshape ? rndi(0, 7) : 0;
    const uint32_t TW = rshape ? (uint32_t)rndi(1, 128) : 64, TH = rshape ? (uint32_t)rndi(1, (int)MIN(128u, 4096 / TW)) : 64;
    const MTLPixelFormat tf = kFmts[fi];
    const MTLSize tgs = MTLSizeMake(kTg[ti][0], kTg[ti][1], 1);
    int bad = 0, rounds = getenv("IRISXE_ROUNDS") ? atoi(getenv("IRISXE_ROUNDS")) : pick(6, 4, 12);
    STEP("cs-dep: %ux%u %s, threadgroup %lux%lu, %d rounds", TW, TH, kFmtN[fi], tgs.width, tgs.height, rounds);
    float k = 0;
    for (int round = 0; round < rounds; round++) {
        k = gSeed ? fmodf(k + pickf(0, 0.05f, 0.95f), 1.0f) : (float)(round + 1) / 8.0f;   // compared after format rounding
        static id<MTLTexture> keep;   // IRISXE_DEP=same: one texture for every round (stale-descriptor test)
        id<MTLTexture> t = newTex(tf, TW, TH, NO, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        if (getenv("IRISXE_DEP") && !strcmp(getenv("IRISXE_DEP"), "same")) { if (!keep) keep = t; t = keep; }
        if (getenv("IRISXE_KEEP")) {   // every round's texture stays alive (a new address each round), CPU-filled 0.9
            static NSMutableArray *all; if (!all) all = [NSMutableArray new]; [all addObject:t];
            static uint8_t fill[64 * 64 * 4]; memset(fill, 0xE6, sizeof fill);
            if (!upload(t, fill)) return 4;
        }
        STEP("round %d texture %p gpuAddress %#llx", round, t, [t respondsToSelector:@selector(gpuAddress)] ?
             (unsigned long long)[(id)t gpuAddress] : 0ull);
        float *o = O.contents;
        for (int i = 0; i < 8192; i++) o[i] = -1;
        // IRISXE_DEP: "" one encoder | "barrier" memoryBarrier between dispatches | "enc" one encoder per dispatch |
        // "cb" the write in its own command buffer
        const char *mode = getenv("IRISXE_DEP") ? getenv("IRISXE_DEP") : "";
        id<MTLCommandBuffer> cb = [gQ commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        // IRISXE_K: "" k via setBytes | "buffer" a fresh shared MTLBuffer per round | "fc" baked in as a function
        // constant (a new pipeline per round, no runtime data at all)
        const char *km = getenv("IRISXE_K") ? getenv("IRISXE_K") : "";
        id<MTLComputePipelineState> pwr = pw;
        if (!strcmp(km, "fc")) {
            MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
            [cv setConstantValue:&k type:MTLDataTypeFloat atIndex:0];
            id<MTLFunction> f = [lib newFunctionWithName:@"d_writefc" constantValues:cv error:&err];
            pwr = f ? [gDev newComputePipelineStateWithFunction:f error:&err] : nil;
            if (!pwr) { STEP("FAIL: fc pipeline: %s", err.localizedDescription.UTF8String); return 3; }
        }
        [e setComputePipelineState:pwr]; [e setTexture:t atIndex:0];
        if (!strcmp(km, "buffer")) [e setBuffer:[gDev newBufferWithBytes:&k length:16 options:MTLResourceStorageModeShared]
                                          offset:0 atIndex:0];
        else [e setBytes:&k length:4 atIndex:0];
        [e dispatchThreads:MTLSizeMake(TW, TH, 1) threadsPerThreadgroup:tgs];
        if (!strcmp(mode, "barrier")) [e memoryBarrierWithScope:MTLBarrierScopeTextures | MTLBarrierScopeBuffers];
        if (!strcmp(mode, "evict")) {   // write 16 MB (>> L3) between the write and the reads
            static id<MTLComputePipelineState> pev; static id<MTLBuffer> big;
            if (!pev) pev = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"d_evict"] error:&err];
            if (!big) big = [gDev newBufferWithLength:16 << 20 options:MTLResourceStorageModePrivate];
            [e setComputePipelineState:pev]; [e setBuffer:big offset:0 atIndex:3];
            [e dispatchThreads:MTLSizeMake((16 << 20) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (!strcmp(mode, "spin")) {   // a long busy kernel between the write and the reads (same encoder)
            [e setComputePipelineState:pspin]; [e setBuffer:O offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        id<MTLBuffer> BB = nil;
        if (!strcmp(mode, "blit")) {   // the write, then a blit copy of the texture, then the reads (all one cb)
            [e endEncoding];
            BB = [gDev newBufferWithLength:64 * 64 * 4 options:MTLResourceStorageModeShared];
            memset(BB.contents, 0xEE, 64 * 64 * 4);
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 64, 1) toBuffer:BB destinationOffset:0 destinationBytesPerRow:256
                destinationBytesPerImage:64 * 64 * 4];
            [bl endEncoding];
            e = [cb computeCommandEncoder];
            [e setTexture:t atIndex:0];
        }
        if (!strcmp(mode, "render")) {   // a trivial render pass (clear a 16x16 target) between write and reads
            [e endEncoding];
            static id<MTLTexture> rt;
            if (!rt) rt = newTex(MTLPixelFormatRGBA8Unorm, 16, 16, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
            rp.colorAttachments[0].texture = rt; rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
            e = [cb computeCommandEncoder];
            [e setTexture:t atIndex:0];
        }
        if (!strcmp(mode, "enc") || !strcmp(mode, "cb") || !strcmp(mode, "cbnowait")) {
            [e endEncoding];
            if (!strcmp(mode, "cb")) { if (!runCB(cb, "write (own cb)")) return 4; cb = [gQ commandBuffer]; }
            if (!strcmp(mode, "cbnowait")) { [cb commit]; cb = [gQ commandBuffer]; }   // back to back, no CPU wait
            e = [cb computeCommandEncoder];
            [e setTexture:t atIndex:0];
        }
        [e setComputePipelineState:ps]; [e setBuffer:O offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(TW, TH, 1) threadsPerThreadgroup:tgs];
        [e setComputePipelineState:pr];
        [e dispatchThreads:MTLSizeMake(TW, TH, 1) threadsPerThreadgroup:tgs];
        [e endEncoding];
        if (!runCB(cb, "write->sample->read")) return 4;
        float want = tf == MTLPixelFormatRGBA8Unorm ? roundf(k * 255) / 255 : tf == MTLPixelFormatRGBA16Float ? (float)(__fp16)k : k;
        int bs = 0, br = 0;
        // RGBA8: 1.5 unorm8 steps -- k * 255 can land on .5, and the hardware's tie rounding is not ours (139.5 -> 139)
        const float tol = tf == MTLPixelFormatRGBA8Unorm ? 1.5f / 255 : 0.002f;
        for (uint32_t i = 0; i < TW * TH; i++) { bs += fabsf(o[i] - want) > tol; br += fabsf(o[4096 + i] - want) > tol; }
        STEP("round %d k=%.3f: sampled bad %d/%u (px0 %.3f), read() bad %d/%u (px0 %.3f) %s", round, k, bs, TW * TH, o[0], br,
             TW * TH, o[4096], bs || br ? "MISMATCH" : "ok");
        if (getenv("IRISXE_DEP_HIST")) {   // which values appear, and where the correct pixels are
            int nv = 0; float vals[8]; int cnt[8];
            for (int i = 0; i < 4096; i++) { int j; for (j = 0; j < nv && fabsf(vals[j] - o[i]) > 0.002f; j++) {}
                if (j == nv && nv < 8) { vals[nv] = o[i]; cnt[nv++] = 0; } if (j < nv) cnt[j]++; }
            char line[256] = ""; for (int j = 0; j < nv; j++) snprintf(line + strlen(line), sizeof line - strlen(line), " %.3f x%d", vals[j], cnt[j]);
            int first = -1, last = -1, runs = 0; bool prev = false;
            for (int i = 0; i < 4096; i++) { bool g = fabsf(o[i] - want) <= 0.002f; if (g) { if (first < 0) first = i; last = i; }
                if (g && !prev) runs++; prev = g; }
            STEP("round %d sampled values:%s | correct px first %d last %d in %d runs (x,y of first: %d,%d)", round, line, first,
                 last, runs, first % 64, first / 64);
        }
        if (getenv("IRISXE_KEEP")) {   // what the texture's memory holds once the GPU is idle
            NSData *d = readback(t, 0); const uint8_t *q = d.bytes; int nb = 0;
            for (int i = 0; d && i < 4096; i++) nb += abs(q[i * 4] - (int)lroundf(k * 255)) > 1;
            STEP("round %d texture memory after the cb: bad %d/4096 (px0 r=%d)", round, nb, d ? q[0] : -1);
        }
        if (BB) {
            const uint8_t *q = BB.contents; int bb = 0;
            for (int i = 0; i < 4096; i++) bb += abs(q[i * 4] - (int)lroundf(k * 255)) > 1;
            STEP("round %d blit copy (same cb, between write and reads): bad %d/4096 (px0 r=%d)", round, bb, q[0]);
        }
        bad += bs + br;
    }
    return bad ? 1 : 0;
}

// Kernel register probe (kext sysctls debug.irisxe_lrireg/lrival/srmreg/srmlo/srmhi, see IrisXeAccel.cpp): the kext
// puts an MI_LOAD_REGISTER_IMM / MI_STORE_REGISTER_MEM into the redundant PIPE_CONTROL slot after our walkers.
static void setK(const char *nm, uint32_t v) {
    if (sysctlbyname(nm, NULL, NULL, &v, sizeof v)) STEP("sysctl %s=%x FAILED (%s)", nm, v, strerror(errno));
}
static id<MTLComputePipelineState> gTwoPso;
static id<MTLBuffer> gTwoBuf;   // bound by every probe dispatch, so it is resident; kernel z writes only its first 1 KB
// two dependent-free dispatches in one command buffer (each walker gets Apple's PIPE_CONTROL pair)
static int twoDispatches(void) {
    NSError *err = nil;
    if (!gTwoPso) {
        id<MTLLibrary> l = [gDev newLibraryWithSource:@"kernel void z(device float *o [[buffer(0)]], uint g [[thread_position_in_grid]]) { o[g] = float(g); }"
                                              options:nil error:&err];
        gTwoPso = [gDev newComputePipelineStateWithFunction:[l newFunctionWithName:@"z"] error:&err];
    }
    if (!gTwoBuf) gTwoBuf = [gDev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:gTwoPso]; [e setBuffer:gTwoBuf offset:0 atIndex:0];
    for (int i = 0; i < 3; i++) [e dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    return runCB(cb, "probe dispatches");
}
// read engine register `reg` through the kext probe; 0xdeadbeef = the store never happened. The store goes to
// offset 2048 of the probe dispatches' own buffer: an unreferenced buffer is not resident in the GPU page tables.
static uint32_t regRead(uint32_t reg) {
    if (!gTwoBuf) gTwoBuf = [gDev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    volatile uint32_t *slot = (volatile uint32_t *)((char *)gTwoBuf.contents + 2048);
    *slot = 0xdeadbeefu;
    uint64_t va = gTwoBuf.gpuAddress + 2048;
    setK("debug.irisxe_srmlo", (uint32_t)va); setK("debug.irisxe_srmhi", (uint32_t)(va >> 32));
    setK("debug.irisxe_srmreg", reg);
    twoDispatches();
    setK("debug.irisxe_srmreg", 0);
    return *slot;
}
// --mmio / --mmiow / --mocs: the kext's forcewake MMIO sysctls (no GPU work)
static int runMmio(int argc, const char **argv) {
    int rc = 0;
    for (int k = 2; k < argc; k++) {
        uint32_t reg = (uint32_t)strtoul(argv[k], NULL, 16), v = 0;
        size_t n = sizeof v;
        const char *eq = strchr(argv[k], '=');
        if (!strcmp(argv[1], "--mocs")) {
            if (sysctlbyname("debug.irisxe_mocs", NULL, NULL, &reg, sizeof reg)) { STEP("mocs %x: %s", reg, strerror(errno)); rc = 1; }
            else STEP("mocs %x programmed (see MOCS line in /var/log/IrisXeAccel.log)", reg);
            continue;
        }
        if (!strcmp(argv[1], "--mmiow")) {
            if (!eq) { STEP("--mmiow wants reg=val"); return 1; }
            v = (uint32_t)strtoul(eq + 1, NULL, 16);
            if (sysctlbyname("debug.irisxe_mmioval", NULL, NULL, &v, sizeof v) ||
                sysctlbyname("debug.irisxe_mmiowr", NULL, NULL, &reg, sizeof reg)) { STEP("MMIOW %05x: %s", reg, strerror(errno)); rc = 1; continue; }
            sysctlbyname("debug.irisxe_mmioval", &v, &n, NULL, 0);
            STEP("MMIOW %05x = %s -> reads %08x", reg, eq + 1, v);
            continue;
        }
        if (sysctlbyname("debug.irisxe_mmiord", NULL, NULL, &reg, sizeof reg)) { STEP("MMIO %05x: %s", reg, strerror(errno)); rc = 1; continue; }
        sysctlbyname("debug.irisxe_mmioval", &v, &n, NULL, 0);
        STEP("MMIO %05x = %08x", reg, v);
    }
    return rc;
}
// --regread <hex reg>...: print each register as the render engine sees it
static int runRegRead(int argc, const char **argv) {
    for (int k = 2; k < argc; k++) {
        uint32_t reg = (uint32_t)strtoul(argv[k], NULL, 16);
        STEP("REG %05x = %08x", reg, regRead(reg));
    }
    return 0;
}

// --dump-air <dir>: compile the --cs kernels (no GPU work) and write each function's AIR bitcode (private
// -[_MTLFunction bitcodeData]) to <dir>/<name>.bc, for the offline path tools/airc -> igcreply -> gen11to12.
static int dumpAir(const char *dir) {
    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:[NSString stringWithUTF8String:kCsSrc] options:nil error:&err];
    if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
    for (NSString *nm in lib.functionNames) {
        id f = [lib newFunctionWithName:nm];
        NSData *bc = [f respondsToSelector:@selector(bitcodeData)] ? [f performSelector:@selector(bitcodeData)] : nil;
        NSString *path = [NSString stringWithFormat:@"%s/%@.bc", dir, nm];
        BOOL ok = [bc isKindOfClass:[NSData class]] && [bc writeToFile:path atomically:NO];
        STEP("%-12s %lu bytes -> %s", nm.UTF8String, (unsigned long)bc.length, ok ? path.UTF8String : "FAILED");
    }
    return 0;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        static const struct { const char *flag; int (*fn)(void); } kModes[] = {
            {"--blit", runBlit}, {"--mps-conv", runMpsConv}, {"--mps-blur", runMpsBlur}, {"--mps-scale", runMpsScale},
            {"--mps-gemm", runMpsGemm}, {"--ci", runCI}, {"--ci-tex", runCITex}, {"--cs", runCS}, {"--cs-dep", runCsDep}, {"--rt-dep", runRtDep},
            {"--mipalias", runMipAlias}};
        int (*fn)(void) = NULL;
        for (int k = 1; k < argc; k++)
            for (size_t m = 0; m < sizeof kModes / sizeof kModes[0]; m++)
                if (!strcmp(argv[k], kModes[m].flag)) fn = kModes[m].fn;
        if (argc >= 3 && (!strcmp(argv[1], "--mmio") || !strcmp(argv[1], "--mmiow") || !strcmp(argv[1], "--mocs")))
            return runMmio(argc, argv);
        if (argc >= 3 && !strcmp(argv[1], "--regread")) {
            for (id<MTLDevice> d in MTLCopyAllDevices())
                if ([d.name containsString:@"Intel"] || [d.name containsString:@"Iris"]) gDev = d;
            if (!gDev) return 2;
            gQ = [gDev newCommandQueue];
            return runRegRead(argc, argv);
        }
        if (argc == 3 && !strcmp(argv[1], "--dump-air")) {
            for (id<MTLDevice> d in MTLCopyAllDevices())
                if ([d.name containsString:@"Intel"] || [d.name containsString:@"Iris"]) gDev = d;
            return gDev ? dumpAir(argv[2]) : 2;
        }
        if (!fn) {
            fprintf(stderr, "usage: irisxemtl --blit|--mps-conv|--mps-blur|--mps-scale|--mps-gemm|--ci|--ci-tex|--cs|--cs-dep\n");
            return 64;
        }
        for (id<MTLDevice> d in MTLCopyAllDevices())
            if ([d.name containsString:@"Intel"] || [d.name containsString:@"Iris"]) gDev = d;
        if (!gDev) { STEP("FAIL: no Intel Metal device"); return 2; }
        STEP("device \"%s\" MPSSupportsMTLDevice=%d", gDev.name.UTF8String, MPSSupportsMTLDevice(gDev));
        gSeed = getenv("IRISXE_SEED") ? strtoull(getenv("IRISXE_SEED"), NULL, 0)
                                      : ((uint64_t)arc4random() << 32 | arc4random()) | 1;
        gRng = gSeed;
        STEP("seed %llu (replay: IRISXE_SEED=%llu)%s", gSeed, gSeed, gSeed ? "" : " -- fixed original values");
        for (int k = 1; k < argc; k++) if (!strcmp(argv[k], "--trace")) installTrace();
        gQ = [gDev newCommandQueue];
        int rc = fn();
        STEP("%s rc=%d (%d check failures)", argv[1], rc, gFails);
        return rc;
    }
}
