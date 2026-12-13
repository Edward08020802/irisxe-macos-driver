// irisxergl: minimal Metal 3D RENDER smoke test for the Iris Xe (Tiger Lake) bring-up (milestone 6).
//
// Renders a red triangle on a blue background into an offscreen 64x64 RGBA8 texture (headless: no drawable),
// blits it to a shared buffer, reads it back, and verifies center=red / corner=blue. Same structure and ISA-patch
// approach as the compute test (tools/irisxe_mtltest): Apple's stock compiler emits Gen11 VS/PS ISA, which we patch
// in place with the verified Gen12 translation (re/diag-accel21/README.md) before dispatch. The 3D pipeline uses
// 3DSTATE/3DPRIMITIVE rather than GPGPU_WALKER, and TWO shaders (vertex + fragment).
//
// Modes: irisxergl [--xlat <dir>] [--find-only <dir>] [--dump <dir>] [--force] [--noclear] [--full]
//   --full        harder test: depth buffer, sampled texture, 256x256 target, 3 frames (see runFull).
//   --blend --formats --sizes --mips --stencil --msaa: one feature test each (milestone 6 remainder).
//   --xlat <dir>  patch every <base>.g11->.g12 pair in <dir> (pre- and post-encode) then render.
//   --find-only   scan+report only, never dispatch (safe on any boot).
// Build: tools/irisxe_rendertest/build.sh -> build/irisxe_rendertest/irisxergl
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>
#import <unistd.h>
#include <time.h>

// uptime-stamped log, matching the kernel trace's "u<ms>" stamps.
#define ISAPATCH_STEP(...) do { fprintf(stderr, "[irisxergl u%.3f] ", clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6); \
                                fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } while (0)
#include "isapatch.h"
#define STEP(...) ISAPATCH_STEP(__VA_ARGS__)

static const char *kSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct VOut { float4 pos [[position]]; float4 col; };\n"
    "vertex VOut vmain(uint vid [[vertex_id]]) {\n"
    "  float2 p[3] = { float2(0.0, 0.8), float2(-0.8, -0.8), float2(0.8, -0.8) };\n"
    "  VOut o; o.pos = float4(p[vid], 0.0, 1.0); o.col = float4(1.0, 0.0, 0.0, 1.0); return o;\n"
    "}\n"
    "fragment float4 fmain(VOut in [[stage_in]]) { return in.col; }\n";

// Decode 3DSTATE_VS (header 0x78100007, dw1 = VS kernel ptr) and 3DSTATE_PS (header 0x7820000a, dw1/dw8/dw10 =
// kernel ptrs for the enabled 8/16/32-pixel dispatch, dw6[2:0] = which are enabled) in the encoded command buffer.
// Reports which PS SIMD runs and the exact kernel offsets so we can be sure the LIVE shaders are the ones patched.
static void dumpRenderState(void) {
    __block int vs = 0, ps = 0;
    forEachRegion(^int(unsigned char *base, size_t n, int shared) {
        for (size_t i = 0; i + 48 <= n; i += 4) {
            uint32_t h = rd32(base + i);
            if (h == 0x78100007U) {
                STEP("3DSTATE_VS @%p (%s) KSP=%#x (dw2hi=%#x)", base + i, shared ? "SHARED" : "priv",
                     rd32(base + i + 4) & ~0x3fU, rd32(base + i + 8));
                vs++;
            } else if (h == 0x7820000aU) {
                uint32_t d6 = rd32(base + i + 24);
                STEP("3DSTATE_PS @%p (%s) enable[8,16,32]=%u,%u,%u KSP0=%#x KSP1=%#x KSP2=%#x", base + i,
                     shared ? "SHARED" : "priv", d6 & 1, (d6 >> 1) & 1, (d6 >> 2) & 1,
                     rd32(base + i + 4) & ~0x3fU, rd32(base + i + 32) & ~0x3fU, rd32(base + i + 40) & ~0x3fU);
                ps++;
            }
        }
        return 0;
    });
    if (!vs) STEP("no 3DSTATE_VS (0x78100007) found");
    if (!ps) STEP("no 3DSTATE_PS (0x7820000a) found");
}

// Locate the instruction base heap DYNAMICALLY (offsets shift because plugin Gen12 kernels differ in size), then
// dump the Metal-INTERNAL PS bytes (the extra 3DSTATE_PS whose 8-pixel dispatch is disabled). Pass 1 reads the live
// KSP offsets from the encoded command buffer: the draw's VS KSP + ps8 KSP (to find/verify the base via our known
// translated kernels) and the internal PS's SIMD16/32 KSPs. Pass 2 finds our VS g12 at base+drawVsKsp, verifies our
// ps8 g12 at base+drawPs8Ksp, and dumps the internal-PS bytes at base+internalKsp to files for offline analysis.
static void classifyInstBase(const char *dir) {
    char p1[512], p2[512]; size_t nvs = 0, nps8 = 0;
    snprintf(p1, sizeof(p1), "%s/vs.g12", dir);  unsigned char *vs12  = readFile(p1, &nvs);
    snprintf(p2, sizeof(p2), "%s/ps8.g12", dir); unsigned char *ps8_12 = readFile(p2, &nps8);
    if (!vs12 || !nvs) { STEP("classifyInstBase: missing %s", p1); free(vs12); free(ps8_12); return; }

    // pass 1: read live KSPs from 3DSTATE_VS (0x78100007) / 3DSTATE_PS (0x7820000a) in the command buffer.
    __block uint32_t drawVs = 0, drawPs8 = 0, intPs16 = 0, intPs32 = 0;
    forEachRegion(^int(unsigned char *base, size_t n, int shared){
        for (size_t i = 0; i + 48 <= n; i += 4) {
            uint32_t h = rd32(base + i);
            if (h == 0x78100007U) { uint32_t ksp = rd32(base + i + 4) & ~0x3fU; if (ksp && !drawVs) drawVs = ksp; }
            else if (h == 0x7820000aU) {
                uint32_t d6 = rd32(base + i + 24);
                uint32_t k0 = rd32(base + i + 4) & ~0x3fU, k1 = rd32(base + i + 32) & ~0x3fU, k2 = rd32(base + i + 40) & ~0x3fU;
                if ((d6 & 1) && k0 && !drawPs8) drawPs8 = k0;            // the DRAW PS: 8-pixel dispatch enabled
                // INTERNAL PS: 8 off, 16/32 on. With SIMD8 off and both 16+32 on, KSP1=SIMD32 and KSP2=SIMD16
                // (Mesa brw_fs_simd_width_for_ksp; confirmed by iga: k1's kernel has M0+M16 halves + slot-group-high RT write)
                else if (!(d6 & 1) && ((d6 >> 1) & 1)) { intPs32 = k1; intPs16 = k2; }
            }
        }
        return 0;
    });
    STEP("KSPs: drawVS=%#x drawPS8=%#x internalPS16=%#x internalPS32=%#x", drawVs, drawPs8, intPs16, intPs32);
    if (!drawVs) { STEP("no draw 3DSTATE_VS KSP found"); free(vs12); free(ps8_12); return; }

    // pass 2: find the instruction base via our VS g12, verify ps8 g12, dump the internal PS.
    uint32_t vKsp = drawVs, p8Ksp = drawPs8, i16 = intPs16, i32 = intPs32;
    __block int found = 0;
    forEachRegion(^int(unsigned char *base, size_t n, int shared){
        for (size_t i = 0; i + nvs <= n; i++) {
            if (memcmp(base + i, vs12, nvs)) continue;
            if (i < vKsp) continue;
            unsigned char *b = base + i - vKsp;                 // candidate instruction base
            if (p8Ksp && nps8 && (size_t)(b - base) + p8Ksp + nps8 <= n &&
                memcmp(b + p8Ksp, ps8_12, nps8)) continue;      // verify our ps8 sits at base+drawPs8
            found++;
            STEP("INSTR-BASE @%p (%s) [VS g12 at +%#x, ps8 verified]", b, shared ? "SHARED" : "priv", vKsp);
            struct { const char *nm; uint32_t off; } mk[2] = {{"internalPS_SIMD32", i32}, {"internalPS_SIMD16", i16}};
            for (int t = 0; t < 2; t++) {
                if (!mk[t].off) continue;
                unsigned char *p = b + mk[t].off;
                size_t avail = (base + n) - p; size_t dl = avail < 1024 ? avail : 1024;
                char hx[80] = ""; for (int q = 0; q < 32 && (size_t)q < avail; q++) sprintf(hx + strlen(hx), "%02x", p[q]);
                STEP("   %s @+%#x: %s", mk[t].nm, mk[t].off, hx);
                char path[512]; snprintf(path, sizeof(path), "%s/%s.bin", dir, mk[t].nm);
                FILE *f = fopen(path, "wb"); if (f) { fwrite(p, 1, dl, f); fclose(f); STEP("   -> wrote %zuB %s", dl, path); }
            }
            // Dump the WHOLE instruction-base region so we can enumerate EVERY Gen11 kernel offline (the complete
            // table the kernel hook must carry). base @ +0 is our VS KSP origin; write from the region start.
            { size_t rem = n; char path[512]; snprintf(path, sizeof(path), "%s/instbase_full.bin", dir);
              FILE *f = fopen(path, "wb"); if (f) { fwrite(base, 1, rem, f); fclose(f);
                STEP("   -> wrote FULL region %zuB %s (base at +%#zx)", rem, path, (size_t)(b - base)); } }
            return 1;
        }
        return 0;
    });
    if (!found) STEP("instruction base not found (our VS g12 not located at the draw VS KSP)");
    free(vs12); free(ps8_12);
}

// --full: a harder render test than the triangle, to find the next Gen11->Gen12 deltas (milestone 6 remainder).
// Per frame, into a 256x256 RGBA8 target with a Depth32Float depth buffer:
//   green triangle (z=0.2) drawn FIRST, then a bigger red triangle (z=0.6) over it -> the overlap must stay green
//   (depth test + depth writes), the rest of the red triangle red; a quad textured from a 4x4 private texture
//   (uploaded by a GPU blit; left half yellow, right half magenta, nearest sampling); 3 frames with different clear
//   colours (blue, cyan, white) so the clear is checked every frame. rc=0 only if every check passes in every frame.
static const char *kFullSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Vtx { float4 pos; float4 col; float4 uv; };\n"
    "struct VOut { float4 pos [[position]]; float4 col; float2 uv; };\n"
    "vertex VOut vfull(uint vid [[vertex_id]], const device Vtx *v [[buffer(0)]]) {\n"
    "  VOut o; o.pos = v[vid].pos; o.col = v[vid].col; o.uv = v[vid].uv.xy; return o;\n"
    "}\n"
    "fragment float4 fcol(VOut in [[stage_in]]) { return in.col; }\n"
    "fragment float4 ftex(VOut in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
    "  return t.sample(s, in.uv);\n"
    "}\n";

typedef struct { float pos[4], col[4], uv[4]; } FullVtx;

static int waitCB(id<MTLCommandBuffer> cb, volatile int *completed, const char *what) {
    [cb commit];
    for (int ms = 0; ms < 6000 && !*completed; ms += 50) usleep(50 * 1000);
    const char *st = cb.status==4?"Completed":cb.status==5?"Error":cb.status==3?"Scheduled":"?";
    STEP("%s: cb.status=%ld(%s) completed=%d GPUstart=%.6f GPUend=%.6f", what, (long)cb.status, st, *completed,
         cb.GPUStartTime, cb.GPUEndTime);
    if (cb.error) STEP("%s: cb.error: %s", what, cb.error.localizedDescription.UTF8String);
    return cb.status == 4;
}

// Seeded randomness for the feature tests (same scheme as tools/irisxe_fwtest): every run prints its seed;
// IRISXE_SEED=<n> replays it, IRISXE_SEED=0 runs the original fixed values, unset picks a new seed. Random colours
// are checked tighter (gTol 6) than the fixed primaries (0x30).
static uint64_t gSeed, gRng;
static int gTol = 0x30;
static uint32_t rnd32(void) {
    uint64_t z = (gRng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}
static int rndi(int lo, int hi) { return lo + (int)(rnd32() % (uint32_t)(hi - lo + 1)); }
static int pick(int fixed, int lo, int hi) { return gSeed ? rndi(lo, hi) : fixed; }
static void initSeed(void) {
    gSeed = getenv("IRISXE_SEED") ? strtoull(getenv("IRISXE_SEED"), NULL, 0)
                                  : ((uint64_t)arc4random() << 32 | arc4random()) | 1;
    gRng = gSeed;
    if (gSeed) gTol = 6;
    STEP("seed %llu (replay: IRISXE_SEED=%llu)%s", gSeed, gSeed, gSeed ? "" : " -- fixed original values");
}
// `fixed` (seed 0) or a random opaque colour
static void pickColour(uint8_t out[4], const uint8_t fixed[4]) {
    for (int c = 0; c < 4; c++) out[c] = gSeed ? (c == 3 ? 255 : (uint8_t)rndi(0, 255)) : fixed[c];
}
// a random colour at least `d` away from `other` in some channel (so the two can be told apart)
static void pickColourApart(uint8_t out[4], const uint8_t fixed[4], const uint8_t other[4], int d) {
    do pickColour(out, fixed);
    while (gSeed && abs(out[0] - other[0]) < d && abs(out[1] - other[1]) < d && abs(out[2] - other[2]) < d);
}
static void setCol(float *col, const uint8_t c[4]) { for (int i = 0; i < 4; i++) col[i] = c[i] / 255.f; }
static MTLClearColor clearOf(const uint8_t c[4]) { return MTLClearColorMake(c[0] / 255., c[1] / 255., c[2] / 255., c[3] / 255.); }

static int near8(const uint8_t *p, const uint8_t *want) {
    for (int i = 0; i < 4; i++) if (abs((int)p[i] - (int)want[i]) > gTol) return 0;
    return 1;
}

static int runFull(id<MTLDevice> dev) {
    const uint32_t W = 256, H = 256;
    NSError *err = nil;
    STEP("[full] compiling shaders...");
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kFullSrc] options:nil error:&err];
    if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
    id<MTLRenderPipelineState> pso[2];
    const char *fn[2] = {"fcol", "ftex"};
    for (int i = 0; i < 2; i++) {
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vfull"];
        pd.fragmentFunction = [lib newFunctionWithName:[NSString stringWithUTF8String:fn[i]]];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        pso[i] = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pso[i]) { STEP("FAIL: pipeline %s: %s", fn[i], err.localizedDescription.UTF8String); return 4; }
    }
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    dd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dd];
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterNearest;
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
    STEP("[full] pipelines ok");

    // vertices: green tri (0-2), red tri (3-5), textured quad (6-11)
    FullVtx v[12] = {
        {{-0.9f, -0.9f, 0.2f, 1}, {0, 1, 0, 1}, {0}}, {{0.1f, -0.9f, 0.2f, 1}, {0, 1, 0, 1}, {0}},
        {{-0.9f, 0.1f, 0.2f, 1}, {0, 1, 0, 1}, {0}},
        {{-0.9f, -0.9f, 0.6f, 1}, {1, 0, 0, 1}, {0}}, {{0.9f, -0.9f, 0.6f, 1}, {1, 0, 0, 1}, {0}},
        {{-0.9f, 0.9f, 0.6f, 1}, {1, 0, 0, 1}, {0}},
        {{0.2f, 0.9f, 0.5f, 1}, {0}, {0, 0}}, {{0.9f, 0.9f, 0.5f, 1}, {0}, {1, 0}}, {{0.2f, 0.2f, 0.5f, 1}, {0}, {0, 1}},
        {{0.9f, 0.9f, 0.5f, 1}, {0}, {1, 0}}, {{0.9f, 0.2f, 0.5f, 1}, {0}, {1, 1}}, {{0.2f, 0.2f, 0.5f, 1}, {0}, {0, 1}},
    };
    id<MTLBuffer> vb = [dev newBufferWithBytes:v length:sizeof(v) options:MTLResourceStorageModeShared];

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    MTLTextureDescriptor *zd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                width:W height:H mipmapped:NO];
    zd.usage = MTLTextureUsageRenderTarget;
    zd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> zt = [dev newTextureWithDescriptor:zd];
    MTLTextureDescriptor *sd2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                 width:4 height:4 mipmapped:NO];
    sd2.usage = MTLTextureUsageShaderRead;
    sd2.storageMode = MTLStorageModePrivate;
    id<MTLTexture> st = [dev newTextureWithDescriptor:sd2];
    id<MTLBuffer> rb = [dev newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
    if (!vb || !rt || !zt || !st || !rb) { STEP("FAIL: alloc"); return 5; }

    // upload the sampled texture with a GPU blit: columns 0-1 yellow, 2-3 magenta
    uint8_t texel[4 * 4 * 4];
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            uint8_t *t = texel + (y * 4 + x) * 4;
            t[0] = 255; t[1] = x < 2 ? 255 : 0; t[2] = x < 2 ? 0 : 255; t[3] = 255;
        }
    id<MTLBuffer> up = [dev newBufferWithBytes:texel length:sizeof(texel) options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        __block volatile int done = 0;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ done = 1; }];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromBuffer:up sourceOffset:0 sourceBytesPerRow:16 sourceBytesPerImage:64 sourceSize:MTLSizeMake(4, 4, 1)
                toTexture:st destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [b endEncoding];
        STEP("[full] texture upload (buffer->texture blit)...");
        if (!waitCB(cb, &done, "[full] upload")) { STEP("[full] FAIL at texture upload"); return 8; }
    }

    // checks, in NDC: depth overlap, red-only, texture left/right, a clear-colour corner
    struct { const char *nm; float x, y; int clear; uint8_t want[4]; } ck[5] = {
        {"depth-overlap(green)", -0.6f, -0.6f, 0, {0, 255, 0, 255}},
        {"red-only", 0.3f, -0.6f, 0, {255, 0, 0, 255}},
        {"tex-left(yellow)", 0.35f, 0.55f, 0, {255, 255, 0, 255}},
        {"tex-right(magenta)", 0.75f, 0.55f, 0, {255, 0, 255, 255}},
        {"corner(clear)", 0.98f, 0.98f, 1, {0}},
    };
    const double clr[3][4] = {{0, 0, 1, 1}, {0, 1, 1, 1}, {1, 1, 1, 1}};
    const char *clrName[3] = {"blue", "cyan", "white"};
    int allOk = 1, anyWritten = 0;
    for (int f = 0; f < 3; f++) {
        memset(rb.contents, 0xAB, W * H * 4);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        __block volatile int done = 0;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ done = 1; }];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(clr[f][0], clr[f][1], clr[f][2], clr[f][3]);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = zt;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = 1.0;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setDepthStencilState:dss];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc setRenderPipelineState:pso[0]];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];   // green, near, FIRST
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:3 vertexCount:3];   // red, far, over it
        [enc setRenderPipelineState:pso[1]];
        [enc setFragmentTexture:st atIndex:0];
        [enc setFragmentSamplerState:smp atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:6 vertexCount:6];   // textured quad
        [enc endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(W, H, 1) toBuffer:rb destinationOffset:0
            destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
        [blit endEncoding];
        char what[64];
        snprintf(what, sizeof(what), "[full frame %d clear=%s]", f, clrName[f]);
        STEP("%s encoding + commit...", what);
        waitCB(cb, &done, what);

        uint8_t *px = (uint8_t *)rb.contents;
        if (px[0] == 0xAB && px[1] == 0xAB && px[W * H * 2] == 0xAB) {
            STEP("%s GPU did NOT write the readback (all sentinel)", what);
            allOk = 0;
            continue;
        }
        anyWritten = 1;
        for (int i = 0; i < 5; i++) {
            int x = (int)((ck[i].x + 1) / 2 * W), y = (int)((1 - ck[i].y) / 2 * H);
            if (x >= (int)W) x = W - 1;
            if (y < 0) y = 0;
            uint8_t want[4];
            for (int c = 0; c < 4; c++)
                want[c] = ck[i].clear ? (uint8_t)(clr[f][c] * 255 + 0.5) : ck[i].want[c];
            uint8_t *p = px + (y * W + x) * 4;
            int ok = near8(p, want);
            allOk &= ok;
            STEP("%s %-22s @(%3d,%3d) RGBA=%3d,%3d,%3d,%3d want %3d,%3d,%3d,%3d %s", what, ck[i].nm, x, y,
                 p[0], p[1], p[2], p[3], want[0], want[1], want[2], want[3], ok ? "ok" : "MISMATCH");
        }
    }
    int rc = allOk ? 0 : (anyWritten ? 7 : 8);
    STEP("[full] %s (rc=%d)", allOk ? "PASS: every check in every frame" : "FAIL: see MISMATCH / sentinel lines", rc);
    return rc;
}

// ---- feature tests (milestone 6 remainder), one per flag; each renders one frame and checks pixels ----
typedef struct { const char *nm; float x, y; uint8_t want[4]; } PixCheck;

// Read texel (x,y) of a readback buffer as RGBA8, whatever the render format was.
static void texelRGBA8(const uint8_t *px, uint32_t W, MTLPixelFormat fmt, int x, int y, uint8_t out[4]) {
    if (fmt == MTLPixelFormatBGRA8Unorm) {
        const uint8_t *p = px + (y * W + x) * 4;
        out[0] = p[2]; out[1] = p[1]; out[2] = p[0]; out[3] = p[3];
    } else if (fmt == MTLPixelFormatRGBA16Float) {
        const __fp16 *p = (const __fp16 *)(px + (y * W + x) * 8);
        for (int c = 0; c < 4; c++) { float f = p[c]; out[c] = (uint8_t)(f <= 0 ? 0 : f >= 1 ? 255 : f * 255 + 0.5f); }
    } else if (fmt == MTLPixelFormatR8Unorm) {
        out[0] = px[y * W + x]; out[1] = 0; out[2] = 0; out[3] = 255;
    } else {
        memcpy(out, px + (y * W + x) * 4, 4);
    }
}

static uint32_t bytesPerPixel(MTLPixelFormat fmt) {
    return fmt == MTLPixelFormatRGBA16Float ? 8 : fmt == MTLPixelFormatR8Unorm ? 1 : 4;
}

static int checkPixels(const char *what, const uint8_t *px, uint32_t W, uint32_t H, MTLPixelFormat fmt,
                       const PixCheck *ck, int n) {
    int ok = 1;
    for (int i = 0; i < n; i++) {
        int x = (int)((ck[i].x + 1) / 2 * W), y = (int)((1 - ck[i].y) / 2 * H);
        if (x >= (int)W) x = W - 1;
        if (y >= (int)H) y = H - 1;
        if (x < 0) x = 0;
        if (y < 0) y = 0;
        uint8_t p[4];
        texelRGBA8(px, W, fmt, x, y, p);
        int good = near8(p, ck[i].want);
        ok &= good;
        STEP("%s %-24s @(%4d,%4d) RGBA=%3d,%3d,%3d,%3d want %3d,%3d,%3d,%3d %s", what, ck[i].nm, x, y, p[0], p[1], p[2],
             p[3], ck[i].want[0], ck[i].want[1], ck[i].want[2], ck[i].want[3], good ? "ok" : "MISMATCH");
    }
    return ok;
}

// Shared setup for the feature tests: Intel device, a queue, the --full shader library (vfull / fcol / ftex).
static id<MTLLibrary> featureLib(id<MTLDevice> dev) {
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kFullSrc] options:nil error:&err];
    if (!lib) STEP("FAIL: compile: %s", err.localizedDescription.UTF8String);
    return lib;
}

// Render one pass into a fresh private WxH target of `fmt` cleared to `clear`, encode `draw`, blit the target to a
// shared buffer, wait, and return the buffer (nil if the GPU never wrote it; *rcOut = 8).
static id<MTLBuffer> renderOne(id<MTLDevice> dev, id<MTLCommandQueue> q, const char *what, uint32_t W, uint32_t H,
                               MTLPixelFormat fmt, MTLClearColor clear,
                               void (^draw)(id<MTLRenderCommandEncoder> enc), int *rcOut) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H
                                mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    uint32_t bpp = bytesPerPixel(fmt);
    id<MTLBuffer> rb = [dev newBufferWithLength:W * H * bpp options:MTLResourceStorageModeShared];
    if (!rt || !rb) { STEP("%s FAIL: alloc", what); *rcOut = 5; return nil; }
    memset(rb.contents, 0xAB, W * H * bpp);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    __block volatile int done = 0;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ done = 1; }];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = clear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    draw(enc);
    [enc endEncoding];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(W, H, 1) toBuffer:rb destinationOffset:0
        destinationBytesPerRow:W * bpp destinationBytesPerImage:W * H * bpp];
    [blit endEncoding];
    waitCB(cb, &done, what);
    const uint8_t *px = (const uint8_t *)rb.contents;
    if (px[0] == 0xAB && px[1] == 0xAB && px[(W * H * bpp) / 2] == 0xAB) {
        STEP("%s GPU did NOT write the readback (all sentinel)", what);
        *rcOut = 8;
        return nil;
    }
    return rb;
}

static id<MTLRenderPipelineState> featurePSO(id<MTLDevice> dev, id<MTLLibrary> lib, const char *frag,
                                             MTLPixelFormat fmt, void (^tweak)(MTLRenderPipelineDescriptor *pd)) {
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"vfull"];
    pd.fragmentFunction = [lib newFunctionWithName:[NSString stringWithUTF8String:frag]];
    pd.colorAttachments[0].pixelFormat = fmt;
    if (tweak) tweak(pd);
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!pso) STEP("FAIL: pipeline %s: %s", frag, err.localizedDescription.UTF8String);
    return pso;
}

// --blend: a target cleared to C; an opaque triangle O, then a quad of colour B at alpha a with source-over blending
// across the top half. Checks O only, O+B blend, C+B blend, C only. Seed 0: 128x128, blue / red / green at 0.5.
// Random: size 16..512 a side, colours, alpha 32..224 /255.
static int runBlend(id<MTLDevice> dev) {
    const uint32_t W = (uint32_t)pick(128, 16, 512), H = (uint32_t)pick(128, 16, 512);
    static const uint8_t kC[4] = {0, 0, 255, 255}, kO[4] = {255, 0, 0, 255}, kB[4] = {0, 255, 0, 255};
    uint8_t C[4], O[4], B[4];
    pickColour(C, kC); pickColour(O, kO); pickColour(B, kB);
    const int a = pick(128, 32, 224);   // 128/255 ~ the original 0.5
    const float af = gSeed ? a / 255.f : 0.5f;
    STEP("[blend] %ux%u clear %d,%d,%d opaque %d,%d,%d blend %d,%d,%d @ %.3f", W, H, C[0], C[1], C[2], O[0], O[1], O[2], B[0],
         B[1], B[2], af);
    id<MTLLibrary> lib = featureLib(dev);
    if (!lib) return 3;
    id<MTLRenderPipelineState> opaque = featurePSO(dev, lib, "fcol", MTLPixelFormatRGBA8Unorm, nil);
    id<MTLRenderPipelineState> blend = featurePSO(dev, lib, "fcol", MTLPixelFormatRGBA8Unorm,
        ^(MTLRenderPipelineDescriptor *pd) {
            MTLRenderPipelineColorAttachmentDescriptor *at = pd.colorAttachments[0];
            at.blendingEnabled = YES;
            at.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            at.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            at.sourceAlphaBlendFactor = MTLBlendFactorOne;
            at.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        });
    if (!opaque || !blend) return 4;
    FullVtx v[9] = {
        {{-0.9f, -0.9f, 0.5f, 1}, {0}, {0}}, {{0.9f, -0.9f, 0.5f, 1}, {0}, {0}}, {{-0.9f, 0.9f, 0.5f, 1}, {0}, {0}},
        {{-0.9f, 0.9f, 0.5f, 1}, {0}, {0}}, {{0.9f, 0.9f, 0.5f, 1}, {0}, {0}}, {{-0.9f, -0.2f, 0.5f, 1}, {0}, {0}},
        {{0.9f, 0.9f, 0.5f, 1}, {0}, {0}}, {{0.9f, -0.2f, 0.5f, 1}, {0}, {0}}, {{-0.9f, -0.2f, 0.5f, 1}, {0}, {0}},
    };
    for (int k = 0; k < 9; k++) { setCol(v[k].col, k < 3 ? O : B); if (k >= 3) v[k].col[3] = af; }
    id<MTLBuffer> vb = [dev newBufferWithBytes:v length:sizeof(v) options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    int rc = 0;
    id<MTLBuffer> rb = renderOne(dev, q, "[blend]", W, H, MTLPixelFormatRGBA8Unorm, clearOf(C),
        ^(id<MTLRenderCommandEncoder> enc) {
            [enc setVertexBuffer:vb offset:0 atIndex:0];
            [enc setRenderPipelineState:opaque];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc setRenderPipelineState:blend];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:3 vertexCount:6];
        }, &rc);
    if (!rb) return rc;
    PixCheck ck[4] = {{"opaque-only", -0.6f, -0.6f, {0}}, {"opaque+blend", -0.6f, 0.0f, {0}},
                      {"clear+blend", 0.6f, 0.6f, {0}}, {"clear-only", 0.95f, -0.95f, {0}}};
    for (int c = 0; c < 3; c++) {
        ck[0].want[c] = O[c]; ck[3].want[c] = C[c];
        ck[1].want[c] = (uint8_t)lroundf(B[c] * af + O[c] * (1 - af));
        ck[2].want[c] = (uint8_t)lroundf(B[c] * af + C[c] * (1 - af));
    }
    for (int k = 0; k < 4; k++) ck[k].want[3] = 255;
    int ok = checkPixels("[blend]", (const uint8_t *)rb.contents, W, H, MTLPixelFormatRGBA8Unorm, ck, 4);
    STEP("[blend] %s (rc=%d)", ok ? "PASS" : "FAIL", ok ? 0 : 7);
    return ok ? 0 : 7;
}

// --formats: the clear + triangle in BGRA8 (swizzled), RGBA16Float (64-bit texel, float clear), R8 (1 byte) and
// (random only) RGBA8. Each is a separate pass with its own pipeline; checks centre = triangle colour and corner = clear
// colour. Seed 0: 96x96, red on blue. Random: size 8..512 a side, colours, format order.
static int runFormats(id<MTLDevice> dev) {
    const uint32_t W = (uint32_t)pick(96, 8, 512), H = (uint32_t)pick(96, 8, 512);
    static const uint8_t kT[4] = {255, 0, 0, 255}, kC[4] = {0, 0, 255, 255};
    uint8_t T[4], C[4];
    pickColour(C, kC); pickColourApart(T, kT, C, 32);
    STEP("[formats] %ux%u triangle %d,%d,%d clear %d,%d,%d", W, H, T[0], T[1], T[2], C[0], C[1], C[2]);
    id<MTLLibrary> lib = featureLib(dev);
    if (!lib) return 3;
    FullVtx v[3] = {
        {{0.0f, 0.8f, 0.5f, 1}, {0}, {0}}, {{-0.8f, -0.8f, 0.5f, 1}, {0}, {0}}, {{0.8f, -0.8f, 0.5f, 1}, {0}, {0}},
    };
    for (int k = 0; k < 3; k++) setCol(v[k].col, T);
    id<MTLBuffer> vb = [dev newBufferWithBytes:v length:sizeof(v) options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    struct { const char *nm; MTLPixelFormat fmt; } F[4] = {
        {"BGRA8Unorm", MTLPixelFormatBGRA8Unorm}, {"RGBA16Float", MTLPixelFormatRGBA16Float},
        {"R8Unorm", MTLPixelFormatR8Unorm}, {"RGBA8Unorm", MTLPixelFormatRGBA8Unorm},
    };
    const int nf = gSeed ? 4 : 3;
    for (int k = nf - 1; k > 0 && gSeed; k--) { int t = rndi(0, k); __typeof__(F[0]) x = F[k]; F[k] = F[t]; F[t] = x; }
    int rc = 0;
    for (int i = 0; i < nf; i++) {
        char what[48];
        snprintf(what, sizeof(what), "[formats %s]", F[i].nm);
        id<MTLRenderPipelineState> pso = featurePSO(dev, lib, "fcol", F[i].fmt, nil);
        if (!pso) { rc = 4; continue; }
        int r = 0;
        id<MTLBuffer> rb = renderOne(dev, q, what, W, H, F[i].fmt, clearOf(C),
            ^(id<MTLRenderCommandEncoder> enc) {
                [enc setVertexBuffer:vb offset:0 atIndex:0];
                [enc setRenderPipelineState:pso];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }, &r);
        if (!rb) { rc = rc ? rc : r; continue; }
        const bool r8 = F[i].fmt == MTLPixelFormatR8Unorm;   // R8 keeps only red
        PixCheck ck[2] = {
            {"centre(triangle)", 0.0f, -0.2f, {T[0], r8 ? 0 : T[1], r8 ? 0 : T[2], 255}},
            {"corner(clear)", -0.95f, 0.95f, {C[0], r8 ? 0 : C[1], r8 ? 0 : C[2], 255}},
        };
        int ok = checkPixels(what, (const uint8_t *)rb.contents, W, H, F[i].fmt, ck, 2);
        STEP("%s %s", what, ok ? "PASS" : "FAIL");
        if (!ok && !rc) rc = 7;
    }
    STEP("[formats] %s (rc=%d)", rc ? "FAIL" : "PASS: all formats", rc);
    return rc;
}

// --sizes: clear blue + red triangle into a large (1920x1080) and an odd-sized (333x77) RGBA8 target; checks the
// centre and all four corners, so a clear that only covers part of the surface (fill size / tiling) shows up.
static int runSizes(id<MTLDevice> dev) {
    id<MTLLibrary> lib = featureLib(dev);
    if (!lib) return 3;
    id<MTLRenderPipelineState> pso = featurePSO(dev, lib, "fcol", MTLPixelFormatRGBA8Unorm, nil);
    if (!pso) return 4;
    // seed 0: 1920x1080 and 333x77, red on blue. Random: one large (1024..3840 x 512..2160), one small (8..500 a side),
    // random colours.
    static const uint8_t kT[4] = {255, 0, 0, 255}, kC[4] = {0, 0, 255, 255};
    uint8_t T[4], C[4];
    pickColour(C, kC); pickColourApart(T, kT, C, 32);
    FullVtx v[3] = {
        {{0.0f, 0.8f, 0.5f, 1}, {0}, {0}}, {{-0.8f, -0.8f, 0.5f, 1}, {0}, {0}}, {{0.8f, -0.8f, 0.5f, 1}, {0}, {0}},
    };
    for (int k = 0; k < 3; k++) setCol(v[k].col, T);
    id<MTLBuffer> vb = [dev newBufferWithBytes:v length:sizeof(v) options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const uint32_t S[2][2] = {{(uint32_t)pick(1920, 1024, 3840), (uint32_t)pick(1080, 512, 2160)},
                              {(uint32_t)pick(333, 8, 500), (uint32_t)pick(77, 8, 500)}};
    STEP("[sizes] %ux%u and %ux%u, triangle %d,%d,%d clear %d,%d,%d", S[0][0], S[0][1], S[1][0], S[1][1], T[0], T[1], T[2],
         C[0], C[1], C[2]);
    int rc = 0;
    for (int i = 0; i < 2; i++) {
        char what[48];
        snprintf(what, sizeof(what), "[sizes %ux%u]", S[i][0], S[i][1]);
        int r = 0;
        id<MTLBuffer> rb = renderOne(dev, q, what, S[i][0], S[i][1], MTLPixelFormatRGBA8Unorm,
            clearOf(C), ^(id<MTLRenderCommandEncoder> enc) {
                [enc setVertexBuffer:vb offset:0 atIndex:0];
                [enc setRenderPipelineState:pso];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }, &r);
        if (!rb) { rc = rc ? rc : r; continue; }
        PixCheck ck[5] = {
            {"centre(triangle)", 0.0f, -0.2f, {T[0], T[1], T[2], 255}},
            {"top-left(clear)", -0.99f, 0.99f, {C[0], C[1], C[2], 255}},
            {"top-right(clear)", 0.99f, 0.99f, {C[0], C[1], C[2], 255}},
            {"bottom-left(clear)", -0.99f, -0.99f, {C[0], C[1], C[2], 255}},
            {"bottom-right(clear)", 0.99f, -0.99f, {C[0], C[1], C[2], 255}},
        };
        int ok = checkPixels(what, (const uint8_t *)rb.contents, S[i][0], S[i][1], MTLPixelFormatRGBA8Unorm, ck, 5);
        STEP("%s %s", what, ok ? "PASS" : "FAIL");
        if (!ok && !rc) rc = 7;
    }
    STEP("[sizes] %s (rc=%d)", rc ? "FAIL" : "PASS: all sizes", rc);
    return rc;
}

// --mips: (a) an 8x8 RGBA8 texture with 4 mip levels, each a solid colour (red/green/blue/yellow), uploaded per level
// by buffer->texture blits, sampled at an explicit level in each screen quadrant; (b) a 2-slice 2D array texture
// (magenta / cyan) sampled per screen half. Checks each quadrant / half colour.
static const char *kMipSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Vtx { float4 pos; float4 col; float4 uv; };\n"
    "struct VOut { float4 pos [[position]]; float4 col; float2 uv; };\n"
    "vertex VOut vfull(uint vid [[vertex_id]], const device Vtx *v [[buffer(0)]]) {\n"
    "  VOut o; o.pos = v[vid].pos; o.col = v[vid].col; o.uv = v[vid].uv.xy; return o;\n"
    "}\n"
    "fragment float4 fmip(VOut in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],\n"
    "                     constant float &lv [[buffer(0)]]) { return t.sample(s, in.uv, level(lv)); }\n"
    "fragment float4 farr(VOut in [[stage_in]], texture2d_array<float> t [[texture(0)]], sampler s [[sampler(0)]],\n"
    "                     constant uint &sl [[buffer(0)]]) { return t.sample(s, in.uv, sl); }\n";

static void quadVerts(FullVtx *o, float x0, float y0, float x1, float y1) {
    const float P[6][4] = {{x0, y1, 0, 0}, {x1, y1, 1, 0}, {x0, y0, 0, 1}, {x1, y1, 1, 0}, {x1, y0, 1, 1}, {x0, y0, 0, 1}};
    for (int i = 0; i < 6; i++) {
        memset(&o[i], 0, sizeof(o[i]));
        o[i].pos[0] = P[i][0]; o[i].pos[1] = P[i][1]; o[i].pos[2] = 0.5f; o[i].pos[3] = 1;
        o[i].uv[0] = P[i][2]; o[i].uv[1] = P[i][3];
    }
}

// Upload a solid colour into (slice, level) of `t` with a buffer->texture blit; returns 1 when the GPU completed it.
static int uploadSolid(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLTexture> t, int slice, int level, uint32_t w,
                       uint32_t h, const uint8_t rgba[4], const char *what) {
    uint32_t n = w * h * 4;
    uint8_t *buf = malloc(n);
    for (uint32_t i = 0; i < w * h; i++) memcpy(buf + i * 4, rgba, 4);
    id<MTLBuffer> up = [dev newBufferWithBytes:buf length:n options:MTLResourceStorageModeShared];
    free(buf);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    __block volatile int done = 0;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ done = 1; }];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:up sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:n sourceSize:MTLSizeMake(w, h, 1)
            toTexture:t destinationSlice:slice destinationLevel:level destinationOrigin:MTLOriginMake(0, 0, 0)];
    [b endEncoding];
    return waitCB(cb, &done, what);
}

// Seed 0: as described. Random: target 64..256 a side; mip texture 2..300 a side (any shape), a random colour per
// level, and the four quadrants show level 0, two random levels and the last; array texture 2..8 slices of 1..64 a
// side, a random colour per slice, two distinct random slices shown.
static int runMips(id<MTLDevice> dev) {
    const uint32_t W = (uint32_t)pick(128, 64, 256), H = (uint32_t)pick(128, 64, 256);
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMipSrc] options:nil error:&err];
    if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
    id<MTLRenderPipelineState> pmip = featurePSO(dev, lib, "fmip", MTLPixelFormatRGBA8Unorm, nil);
    id<MTLRenderPipelineState> parr = featurePSO(dev, lib, "farr", MTLPixelFormatRGBA8Unorm, nil);
    if (!pmip || !parr) return 4;
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterNearest;
    sd.mipFilter = MTLSamplerMipFilterNearest;
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
    id<MTLCommandQueue> q = [dev newCommandQueue];

    // (a) mip texture
    const uint32_t MW = (uint32_t)pick(8, 2, 300), MH = (uint32_t)pick(8, 2, 300);
    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                width:MW height:MH mipmapped:YES];
    md.usage = MTLTextureUsageShaderRead;
    md.storageMode = MTLStorageModePrivate;
    id<MTLTexture> mt = [dev newTextureWithDescriptor:md];
    const int nl = (int)mt.mipmapLevelCount;
    static const uint8_t kLc[4][4] = {{255, 0, 0, 255}, {0, 255, 0, 255}, {0, 0, 255, 255}, {255, 255, 0, 255}};
    uint8_t lc[16][4];
    for (int l = 0; l < nl; l++) pickColourApart(lc[l], kLc[l & 3], l ? lc[l - 1] : kLc[3], 40);
    int show[4] = {0, 1, 2, 3};   // which level each quadrant samples
    if (gSeed) { show[0] = 0; show[1] = rndi(0, nl - 1); show[2] = rndi(0, nl - 1); show[3] = nl - 1; }
    const int *showp = show;   // blocks cannot capture arrays
    STEP("[mips] %ux%u texture has %d levels; quadrants show levels %d %d %d %d", MW, MH, nl, show[0], show[1], show[2],
         show[3]);
    for (int l = 0; l < nl; l++) {
        char what[48];
        snprintf(what, sizeof(what), "[mips upload level %d]", l);
        if (!uploadSolid(dev, q, mt, 0, l, MAX(1u, MW >> l), MAX(1u, MH >> l), lc[l], what)) {
            STEP("[mips] FAIL at upload"); return 8;
        }
    }
    FullVtx mv[24];
    quadVerts(mv + 0, -0.9f, 0.1f, -0.1f, 0.9f);    // level 0 top-left
    quadVerts(mv + 6, 0.1f, 0.1f, 0.9f, 0.9f);      // level 1 top-right
    quadVerts(mv + 12, -0.9f, -0.9f, -0.1f, -0.1f); // level 2 bottom-left
    quadVerts(mv + 18, 0.1f, -0.9f, 0.9f, -0.1f);   // level 3 bottom-right
    id<MTLBuffer> mvb = [dev newBufferWithBytes:mv length:sizeof(mv) options:MTLResourceStorageModeShared];
    int rc = 0;
    id<MTLBuffer> rb = renderOne(dev, q, "[mips levels]", W, H, MTLPixelFormatRGBA8Unorm, MTLClearColorMake(0, 0, 0, 1),
        ^(id<MTLRenderCommandEncoder> enc) {
            [enc setRenderPipelineState:pmip];
            [enc setVertexBuffer:mvb offset:0 atIndex:0];
            [enc setFragmentTexture:mt atIndex:0];
            [enc setFragmentSamplerState:smp atIndex:0];
            for (int l = 0; l < 4; l++) {
                float lv = (float)showp[l];
                [enc setFragmentBytes:&lv length:sizeof(lv) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:l * 6 vertexCount:6];
            }
        }, &rc);
    int ok = 1;
    if (rb) {
        PixCheck ck[4] = {{"quadrant TL", -0.5f, 0.5f, {0}}, {"quadrant TR", 0.5f, 0.5f, {0}},
                          {"quadrant BL", -0.5f, -0.5f, {0}}, {"quadrant BR", 0.5f, -0.5f, {0}}};
        char nms[4][32];
        for (int k = 0; k < 4; k++) { memcpy(ck[k].want, lc[show[k]], 4); snprintf(nms[k], 32, "%s level %d", ck[k].nm, show[k]);
                                      ck[k].nm = nms[k]; }
        ok &= checkPixels("[mips levels]", (const uint8_t *)rb.contents, W, H, MTLPixelFormatRGBA8Unorm, ck, 4);
    } else ok = 0;

    // (b) 2-slice array texture
    const uint32_t AW = (uint32_t)pick(4, 1, 64), AH = (uint32_t)pick(4, 1, 64);
    const int ns = pick(2, 2, 8);
    MTLTextureDescriptor *ad = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                width:AW height:AH mipmapped:NO];
    ad.textureType = MTLTextureType2DArray;
    ad.arrayLength = ns;
    ad.usage = MTLTextureUsageShaderRead;
    ad.storageMode = MTLStorageModePrivate;
    id<MTLTexture> at = [dev newTextureWithDescriptor:ad];
    static const uint8_t kSc[2][4] = {{255, 0, 255, 255}, {0, 255, 255, 255}};
    uint8_t sc[8][4];
    for (int s = 0; s < ns; s++) pickColourApart(sc[s], kSc[s & 1], s ? sc[s - 1] : kSc[1], 40);
    uint32_t shs[2] = {0, 1};
    if (gSeed) { shs[0] = (uint32_t)rndi(0, ns - 1); do shs[1] = (uint32_t)rndi(0, ns - 1); while (shs[1] == shs[0]); }
    const uint32_t *shsp = shs;
    STEP("[mips] array %ux%u x %d slices; halves show slices %u %u", AW, AH, ns, shs[0], shs[1]);
    for (int s = 0; s < ns; s++) {
        char what[48];
        snprintf(what, sizeof(what), "[mips upload slice %d]", s);
        if (!uploadSolid(dev, q, at, s, 0, AW, AH, sc[s], what)) { STEP("[mips] FAIL at array upload"); return 8; }
    }
    FullVtx av[12];
    quadVerts(av + 0, -0.9f, -0.9f, -0.1f, 0.9f);   // slice 0 left
    quadVerts(av + 6, 0.1f, -0.9f, 0.9f, 0.9f);     // slice 1 right
    id<MTLBuffer> avb = [dev newBufferWithBytes:av length:sizeof(av) options:MTLResourceStorageModeShared];
    int rc2 = 0;
    id<MTLBuffer> rb2 = renderOne(dev, q, "[mips array]", W, H, MTLPixelFormatRGBA8Unorm, MTLClearColorMake(0, 0, 0, 1),
        ^(id<MTLRenderCommandEncoder> enc) {
            [enc setRenderPipelineState:parr];
            [enc setVertexBuffer:avb offset:0 atIndex:0];
            [enc setFragmentTexture:at atIndex:0];
            [enc setFragmentSamplerState:smp atIndex:0];
            for (uint32_t s = 0; s < 2; s++) {
                [enc setFragmentBytes:&shsp[s] length:sizeof(shsp[s]) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:s * 6 vertexCount:6];
            }
        }, &rc2);
    if (rb2) {
        PixCheck ck[2] = {{"left half", -0.5f, 0.0f, {0}}, {"right half", 0.5f, 0.0f, {0}}};
        memcpy(ck[0].want, sc[shs[0]], 4); memcpy(ck[1].want, sc[shs[1]], 4);
        ok &= checkPixels("[mips array]", (const uint8_t *)rb2.contents, W, H, MTLPixelFormatRGBA8Unorm, ck, 2);
    } else ok = 0;
    int r = ok ? 0 : (rb || rb2) ? 7 : (rc ? rc : rc2);
    STEP("[mips] %s (rc=%d)", ok ? "PASS: mip levels + array slices" : "FAIL", r);
    return r;
}

// --stencil: Depth32Float_Stencil8 attachment cleared to stencil 0. A green centre quad writes stencil 1 (always,
// replace); then a full-screen red quad is drawn only where stencil == 0 -> centre green, outside red.
// Seed 0: as described, 128x128, quad +-0.4, ref 1. Random: size 16..512 a side, quad inside +-0.8, reference
// 1..255, colours, and pass 2 either "== 0" (draws outside the quad) or "== ref" (draws over the quad only).
// IRISXE_STENCIL_OP=invert: SpriteKit's SKShapeNode even-odd fill states instead (its stencil batch hangs the GPU,
// the REPLACE form above does not): write pass compare GREATER, stencil-fail INVERT, pass KEEP, masks 0x01, both faces,
// drawn with ref 1 (no-op) then ref 0 (inverts the quad to 1); cover pass NOTEQUAL ref 0 mask 0x01 -> inside only.
// IRISXE_STENCIL_SIZE=WxH overrides the size. IRISXE_STENCIL_CANARY=1 places the depth/stencil texture at offset 0 of
// a placement heap with a 256 KB canary buffer right behind it (stencil is the texture's last plane), and FAILs if any
// canary byte changed: TGL's depth/stencil unit addresses the stencil Y-major, which can need more memory than the
// W-major allocation Apple's Gen11 driver made (SpriteKit 320x240: the overrun wiped the next batch and hung the GPU).
static int runStencil(id<MTLDevice> dev) {
    uint32_t W = (uint32_t)pick(128, 16, 512), H = (uint32_t)pick(128, 16, 512);
    if (getenv("IRISXE_STENCIL_SIZE")) sscanf(getenv("IRISXE_STENCIL_SIZE"), "%ux%u", &W, &H);
    const bool canary = getenv("IRISXE_STENCIL_CANARY") && atoi(getenv("IRISXE_STENCIL_CANARY"));
    const NSUInteger kCanary = 256 * 1024;
    const char *sop = getenv("IRISXE_STENCIL_OP");
    const bool inv = sop && !strcmp(sop, "invert");
    const int ref = inv ? 0 : pick(1, 1, 255), inside = inv ? 1 : pick(0, 0, 1);
    float qx0 = -0.4f, qy0 = -0.4f, qx1 = 0.4f, qy1 = 0.4f;
    if (gSeed) { qx0 = rndi(-80, 30) / 100.f; qx1 = qx0 + rndi(40, (int)(80 - qx0 * 100)) / 100.f;
                 qy0 = rndi(-80, 30) / 100.f; qy1 = qy0 + rndi(40, (int)(80 - qy0 * 100)) / 100.f; }
    static const uint8_t kQ[4] = {0, 255, 0, 255}, kF[4] = {255, 0, 0, 255}, kC[4] = {0, 0, 0, 255};
    uint8_t Q[4], F[4], C[4];
    pickColour(C, kC); pickColourApart(Q, kQ, C, 40); pickColourApart(F, kF, Q, 40);
    while (gSeed && abs(F[0] - C[0]) < 40 && abs(F[1] - C[1]) < 40 && abs(F[2] - C[2]) < 40) pickColourApart(F, kF, Q, 40);
    STEP("[stencil] %ux%u quad (%.2f,%.2f)-(%.2f,%.2f) ref %d pass 2 %s", W, H, qx0, qy0, qx1, qy1, ref,
         inside ? "== ref (inside)" : "== 0 (outside)");
    id<MTLLibrary> lib = featureLib(dev);
    if (!lib) return 3;
    void (^ds)(MTLRenderPipelineDescriptor *) = ^(MTLRenderPipelineDescriptor *pd) {
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        pd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    };
    id<MTLRenderPipelineState> pso = featurePSO(dev, lib, "fcol", MTLPixelFormatRGBA8Unorm, ds);
    if (!pso) return 4;
    MTLDepthStencilDescriptor *wr = [MTLDepthStencilDescriptor new];
    wr.frontFaceStencil.stencilCompareFunction = MTLCompareFunctionAlways;
    wr.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
    if (inv) {
        wr.frontFaceStencil.stencilCompareFunction = MTLCompareFunctionGreater;
        wr.frontFaceStencil.stencilFailureOperation = MTLStencilOperationInvert;
        wr.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationKeep;
        wr.frontFaceStencil.readMask = 1;
        wr.frontFaceStencil.writeMask = 1;
    }
    wr.backFaceStencil = wr.frontFaceStencil;
    MTLDepthStencilDescriptor *te = [MTLDepthStencilDescriptor new];
    te.frontFaceStencil.stencilCompareFunction = MTLCompareFunctionEqual;   // against ref (inside) or 0 (outside)
    if (inv) {
        te.frontFaceStencil.stencilCompareFunction = MTLCompareFunctionNotEqual;
        te.frontFaceStencil.readMask = 1;
        te.frontFaceStencil.writeMask = 0;
    }
    te.backFaceStencil = te.frontFaceStencil;
    id<MTLDepthStencilState> sWrite = [dev newDepthStencilStateWithDescriptor:wr];
    id<MTLDepthStencilState> sTest = [dev newDepthStencilStateWithDescriptor:te];
    FullVtx v[12];
    quadVerts(v + 0, qx0, qy0, qx1, qy1);
    quadVerts(v + 6, -1.0f, -1.0f, 1.0f, 1.0f);
    for (int i = 0; i < 6; i++) { setCol(v[i].col, Q); setCol(v[i + 6].col, F); }
    id<MTLBuffer> vb = [dev newBufferWithBytes:v length:sizeof(v) options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    MTLTextureDescriptor *zd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                MTLPixelFormatDepth32Float_Stencil8 width:W height:H mipmapped:NO];
    zd.usage = MTLTextureUsageRenderTarget;
    zd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> zs = nil;
    id<MTLBuffer> cy = nil, cyIn = nil, cyOut = nil;
    NSUInteger zsSize = 0;
    if (canary) {
        MTLSizeAndAlign za = [dev heapTextureSizeAndAlignWithDescriptor:zd];
        MTLSizeAndAlign ba = [dev heapBufferSizeAndAlignWithLength:kCanary options:MTLResourceStorageModePrivate];
        zsSize = za.size;
        NSUInteger cyOff = (za.size + ba.align - 1) / ba.align * ba.align;
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        hd.size = cyOff + ba.size;
        id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
        zs = [heap newTextureWithDescriptor:zd offset:0];
        cy = [heap newBufferWithLength:kCanary options:MTLResourceStorageModePrivate offset:cyOff];
        cyIn = [dev newBufferWithLength:kCanary options:MTLResourceStorageModeShared];
        cyOut = [dev newBufferWithLength:kCanary options:MTLResourceStorageModeShared];
        if (!heap || !zs || !cy || !cyIn || !cyOut) { STEP("[stencil] FAIL: canary heap alloc"); return 5; }
        for (NSUInteger i = 0; i < kCanary; i++) ((uint8_t *)cyIn.contents)[i] = (uint8_t)(0xA5 ^ (i >> 12));
        STEP("[stencil] canary: d/s texture %lu B (align %lu) at heap 0, canary %lu B at heap +%lx (gpu %llx..%llx)",
             (unsigned long)za.size, (unsigned long)za.align, (unsigned long)kCanary, (unsigned long)cyOff,
             cy.gpuAddress, cy.gpuAddress + kCanary);
    } else zs = [dev newTextureWithDescriptor:zd];
    id<MTLBuffer> rb = [dev newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
    if (!rt || !zs || !rb) { STEP("[stencil] FAIL: alloc"); return 5; }
    memset(rb.contents, 0xAB, W * H * 4);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const char *cs = getenv("IRISXE_STENCIL_CANARY");
    if (canary && atoi(cs) == 2) {   // =2: seed the canary in its own command buffer first
        id<MTLCommandBuffer> cb0 = [q commandBuffer];
        id<MTLBlitCommandEncoder> b0 = [cb0 blitCommandEncoder];
        [b0 copyFromBuffer:cyIn sourceOffset:0 toBuffer:cy destinationOffset:0 size:kCanary];
        [b0 endEncoding];
        [cb0 commit];
        [cb0 waitUntilCompleted];
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    __block volatile int done = 0;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ done = 1; }];
    if (canary && atoi(cs) != 2) {   // =1: seed it in the same command buffer, ahead of the stencil pass
        id<MTLBlitCommandEncoder> b0 = [cb blitCommandEncoder];
        [b0 copyFromBuffer:cyIn sourceOffset:0 toBuffer:cy destinationOffset:0 size:kCanary];
        [b0 endEncoding];
    }
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = clearOf(C);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.depthAttachment.texture = zs;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 1.0;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.stencilAttachment.texture = zs;
    rp.stencilAttachment.loadAction = MTLLoadActionClear;
    rp.stencilAttachment.clearStencil = 0;
    rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:pso];
    [enc setVertexBuffer:vb offset:0 atIndex:0];
    [enc setDepthStencilState:sWrite];
    if (inv) {   // SpriteKit's order: ref 1 first (GREATER passes -> KEEP, no change), then ref 0 (fails -> INVERT)
        [enc setStencilReferenceValue:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
    [enc setStencilReferenceValue:ref];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [enc setDepthStencilState:sTest];
    [enc setStencilReferenceValue:inside && !inv ? ref : 0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:6 vertexCount:6];
    [enc endEncoding];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(W, H, 1) toBuffer:rb destinationOffset:0
        destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
    if (canary) [blit copyFromBuffer:cy sourceOffset:0 toBuffer:cyOut destinationOffset:0 size:kCanary];
    [blit endEncoding];
    waitCB(cb, &done, "[stencil]");
    const uint8_t *px = (const uint8_t *)rb.contents;
    if (px[0] == 0xAB && px[W * H * 2] == 0xAB) { STEP("[stencil] GPU did NOT write the readback"); return 8; }
    PixCheck ck[2] = {{"inside quad (stencil=ref)", (qx0 + qx1) / 2, (qy0 + qy1) / 2, {0}},
                      {"outside (stencil=0)", -0.9f, 0.9f, {0}}};
    memcpy(ck[0].want, inside ? F : Q, 4); memcpy(ck[1].want, inside ? C : F, 4);
    int ok = checkPixels("[stencil]", px, W, H, MTLPixelFormatRGBA8Unorm, ck, 2);
    if (canary) {   // which canary bytes changed: count, first/last, and how many 4 KB pages were hit
        const uint8_t *a = (const uint8_t *)cyIn.contents, *b = (const uint8_t *)cyOut.contents;
        NSUInteger n = 0, first = kCanary, last = 0, pages = 0;
        for (NSUInteger pg = 0; pg < kCanary; pg += 4096) {
            NSUInteger m = 0;
            for (NSUInteger i = pg; i < pg + 4096; i++)
                if (a[i] != b[i]) { m++; if (first == kCanary) first = i; last = i; }
            n += m; pages += m != 0;
        }
        if (n) STEP("[stencil] CANARY HIT: %lu bytes in %lu pages changed, +%lx..+%lx past the %lu B d/s texture "
                    "(byte@first %02x want %02x)", (unsigned long)n, (unsigned long)pages, (unsigned long)first,
                    (unsigned long)last, (unsigned long)zsSize, b[first], a[first]);
        else STEP("[stencil] canary intact (%lu B behind the d/s texture)", (unsigned long)kCanary);
        ok = ok && !n;
    }
    STEP("[stencil] %s (rc=%d)", ok ? "PASS" : "FAIL", ok ? 0 : 7);
    return ok ? 0 : 7;
}

// --msaa: a 4x multisampled RGBA8 target cleared blue, a red triangle, resolved (storeAction MultisampleResolve) into
// a single-sample texture that is read back. Checks centre red, corner blue, and that an edge pixel is a red/blue mix
// (proves samples were really resolved, not just one sample copied).
// Seed 0: 128x128, 4x, red on blue. Random: size 16..512 a side, 2x / 4x / 8x (whatever the device supports),
// colours at least 128 apart in one channel (so a resolved edge mix is visible).
static int runMsaa(id<MTLDevice> dev) {
    uint32_t W = (uint32_t)pick(128, 16, 512), H = (uint32_t)pick(128, 16, 512);
    int ns = 4;
    if (gSeed) { static const int kN[3] = {2, 4, 8}; do ns = kN[rndi(0, 2)]; while (![dev supportsTextureSampleCount:ns]); }
    if (getenv("IRISXE_MSAA")) sscanf(getenv("IRISXE_MSAA"), "%ux%ux%d", &W, &H, &ns);   // debug override: WxHxN
    static const uint8_t kT[4] = {255, 0, 0, 255}, kC[4] = {0, 0, 255, 255};
    uint8_t T[4], C[4];
    pickColour(C, kC); pickColourApart(T, kT, C, 128);
    STEP("[msaa] %ux%u %dx, triangle %d,%d,%d clear %d,%d,%d", W, H, ns, T[0], T[1], T[2], C[0], C[1], C[2]);
    id<MTLLibrary> lib = featureLib(dev);
    if (!lib) return 3;
    id<MTLRenderPipelineState> pso = featurePSO(dev, lib, "fcol", MTLPixelFormatRGBA8Unorm,
        ^(MTLRenderPipelineDescriptor *pd) { pd.rasterSampleCount = ns; });
    if (!pso) return 4;
    FullVtx v[3] = {
        {{0.0f, 0.8f, 0.5f, 1}, {0}, {0}}, {{-0.8f, -0.8f, 0.5f, 1}, {0}, {0}}, {{0.8f, -0.8f, 0.5f, 1}, {0}, {0}},
    };
    for (int k = 0; k < 3; k++) setCol(v[k].col, T);
    id<MTLBuffer> vb = [dev newBufferWithBytes:v length:sizeof(v) options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                width:W height:H mipmapped:NO];
    md.textureType = MTLTextureType2DMultisample;
    md.sampleCount = ns;
    md.usage = MTLTextureUsageRenderTarget;
    md.storageMode = MTLStorageModePrivate;
    id<MTLTexture> ms = [dev newTextureWithDescriptor:md];
    MTLTextureDescriptor *rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                width:W height:H mipmapped:NO];
    rd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> res = [dev newTextureWithDescriptor:rd];
    id<MTLBuffer> rb = [dev newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
    if (!ms || !res || !rb) { STEP("[msaa] FAIL: alloc"); return 5; }
    memset(rb.contents, 0xAB, W * H * 4);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    __block volatile int done = 0;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ done = 1; }];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = ms;
    rp.colorAttachments[0].resolveTexture = res;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = clearOf(C);
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:pso];
    [enc setVertexBuffer:vb offset:0 atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:res sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(W, H, 1) toBuffer:rb destinationOffset:0
        destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
    [blit endEncoding];
    waitCB(cb, &done, "[msaa]");
    const uint8_t *px = (const uint8_t *)rb.contents;
    if (px[0] == 0xAB && px[W * H * 2] == 0xAB) { STEP("[msaa] GPU did NOT write the readback"); return 8; }
    PixCheck ck[2] = {{"centre(triangle)", 0.0f, -0.2f, {T[0], T[1], T[2], 255}},
                      {"corner(clear)", -0.95f, 0.95f, {C[0], C[1], C[2], 255}}};
    int ok = checkPixels("[msaa]", px, W, H, MTLPixelFormatRGBA8Unorm, ck, 2);
    // resolved edge pixels: over the whole image, in the channel where the two colours differ most, values clearly
    // between them (one row is not enough -- on a given row both edges can fall where all samples agree)
    int dc = 0;
    for (int c = 1; c < 3; c++) if (abs(T[c] - C[c]) > abs(T[dc] - C[dc])) dc = c;
    int mixed = 0, mx = -1, my = -1;
    for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < W; x++) {
            const uint8_t *p = px + (y * W + x) * 4;
            if (p[dc] > MIN(T[dc], C[dc]) + 8 && p[dc] < MAX(T[dc], C[dc]) - 8) { if (!mixed++) { mx = (int)x; my = (int)y; } }
        }
    if (mixed) STEP("[msaa] %d resolved edge pixels, first @(%d,%d) RGBA=%d,%d,%d,%d -> resolved mix ok", mixed, mx, my,
                    px[(my * W + mx) * 4], px[(my * W + mx) * 4 + 1], px[(my * W + mx) * 4 + 2], px[(my * W + mx) * 4 + 3]);
    if (!mixed || !ok) {
        if (!mixed) STEP("[msaa] no resolved edge pixel anywhere -> samples NOT resolved (MISMATCH)");
        for (uint32_t yy = 0; yy < H; yy += MAX(1u, H / 32)) {   // coarse picture: T triangle, C clear, m mixed, 0/? other
            char row[80] = "";
            uint32_t n = 0;
            for (uint32_t xx = 0; xx < W && n < 64; xx += MAX(1u, W / 64)) {
                const uint8_t *p = px + (yy * W + xx) * 4;
                row[n++] = abs(p[dc] - T[dc]) <= 8 ? 'T' : abs(p[dc] - C[dc]) <= 8 ? 'C' : p[3] == 0 ? '0' : 'm';
            }
            row[n] = 0;
            STEP("[msaa] y=%3u %s", yy, row);
        }
    }
    mixed = mixed > 0;
    ok &= mixed;
    STEP("[msaa] %s (rc=%d)", ok ? "PASS" : "FAIL", ok ? 0 : 7);
    return ok ? 0 : 7;
}

// --cbuf: fragment shaders that read buffers the compiler cannot push -- SceneKit's plugin-compiled PSes pull their
// constants through a binding-table surface (oword block reads, BTI 19) and its first frame hangs the GPU on a page
// fault at a garbage VA; every other render test only pushes constants (setFragmentBytes). A full-screen quad whose
// colour is table[(x ^ 7y) & 255] from (c) a 4 KB `constant` struct, (d) a `const device float4 *`, (m) three constant
// buffers like SceneKit's (small, large, small: a + table[i] * b with a = 0, b = 1). Every pixel is checked (+-1).
// IRISXE_CBUF=c|d|m runs one pass (a hang costs a reboot). Seed 0: 64x64 and table[i] = (i, 255-i, 4i, 255);
// random: size 8..512 a side and random table bytes.
static const char *kCbufSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Vtx { float4 pos; float4 col; float4 uv; };\n"
    "struct VOut { float4 pos [[position]]; float4 col; float2 uv; };\n"
    "struct CB { float4 c[256]; };\n"
    "vertex VOut vfull(uint vid [[vertex_id]], const device Vtx *v [[buffer(0)]]) {\n"
    "  VOut o; o.pos = v[vid].pos; o.col = v[vid].col; o.uv = v[vid].uv.xy; return o;\n"
    "}\n"
    "static uint cbIdx(float4 p) { return (uint(p.x) ^ (uint(p.y) * 7u)) & 255u; }\n"
    "fragment float4 fcbuf(VOut in [[stage_in]], constant CB &u [[buffer(0)]]) { return u.c[cbIdx(in.pos)]; }\n"
    "fragment float4 fdbuf(VOut in [[stage_in]], const device float4 *d [[buffer(0)]]) { return d[cbIdx(in.pos)]; }\n"
    "fragment float4 fmbuf(VOut in [[stage_in]], constant float4 &a [[buffer(0)]], constant CB &u [[buffer(1)]],\n"
    "                      constant float4 &b [[buffer(2)]]) { return a + u.c[cbIdx(in.pos)] * b; }\n";

static int runCbuf(id<MTLDevice> dev) {
    const uint32_t W = (uint32_t)pick(64, 8, 512), H = (uint32_t)pick(64, 8, 512);
    uint8_t tb[256][4];
    for (int i = 0; i < 256; i++) {
        if (gSeed) { uint32_t r = rnd32(); memcpy(tb[i], &r, 4); }
        else { tb[i][0] = (uint8_t)i; tb[i][1] = (uint8_t)(255 - i); tb[i][2] = (uint8_t)(4 * i); tb[i][3] = 255; }
    }
    float tf[256][4];
    for (int i = 0; i < 256; i++) for (int c = 0; c < 4; c++) tf[i][c] = tb[i][c] / 255.f;
    const char *only = getenv("IRISXE_CBUF");
    STEP("[cbuf] %ux%u passes %s", W, H, only ? only : "c,d,m");
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kCbufSrc] options:nil error:&err];
    if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
    FullVtx v[6] = {
        {{-1, -1, 0.5f, 1}, {0}, {0}}, {{1, -1, 0.5f, 1}, {0}, {0}}, {{-1, 1, 0.5f, 1}, {0}, {0}},
        {{-1, 1, 0.5f, 1}, {0}, {0}}, {{1, -1, 0.5f, 1}, {0}, {0}}, {{1, 1, 0.5f, 1}, {0}, {0}},
    };
    id<MTLBuffer> vb = [dev newBufferWithBytes:v length:sizeof(v) options:MTLResourceStorageModeShared];
    id<MTLBuffer> tbuf = [dev newBufferWithBytes:tf length:sizeof(tf) options:MTLResourceStorageModeShared];
    static const float kA[4] = {0, 0, 0, 0}, kB[4] = {1, 1, 1, 1};
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const char *names[3] = {"c", "d", "m"}, *frags[3] = {"fcbuf", "fdbuf", "fmbuf"};
    int rc = 0;
    for (int p = 0; p < 3; p++) {
        if (only && !strchr(only, names[p][0])) continue;
        char what[32];
        snprintf(what, sizeof what, "[cbuf %s]", names[p]);
        id<MTLRenderPipelineState> pso = featurePSO(dev, lib, frags[p], MTLPixelFormatRGBA8Unorm, nil);
        if (!pso) return 4;
        int prc = 0;
        id<MTLBuffer> rb = renderOne(dev, q, what, W, H, MTLPixelFormatRGBA8Unorm, MTLClearColorMake(0, 0, 0, 0),
            ^(id<MTLRenderCommandEncoder> enc) {
                [enc setRenderPipelineState:pso];
                [enc setVertexBuffer:vb offset:0 atIndex:0];
                if (p == 2) {
                    [enc setFragmentBytes:kA length:sizeof(kA) atIndex:0];
                    [enc setFragmentBuffer:tbuf offset:0 atIndex:1];
                    [enc setFragmentBytes:kB length:sizeof(kB) atIndex:2];
                } else {
                    [enc setFragmentBuffer:tbuf offset:0 atIndex:0];
                }
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            }, &prc);
        if (!rb) { rc = prc; continue; }
        const uint8_t *px = (const uint8_t *)rb.contents;
        uint32_t bad = 0, fx = 0, fy = 0;
        for (uint32_t y = 0; y < H; y++)
            for (uint32_t x = 0; x < W; x++) {
                const uint8_t *g = px + (y * W + x) * 4, *want = tb[(x ^ (y * 7)) & 255];
                int d = 0;
                for (int c = 0; c < 4; c++) d |= abs(g[c] - want[c]) > 1;
                if (d && !bad++) { fx = x; fy = y; }
            }
        if (bad) {
            const uint8_t *g = px + (fy * W + fx) * 4, *want = tb[(fx ^ (fy * 7)) & 255];
            STEP("%s FAIL: %u/%u pixels wrong; first @(%u,%u) RGBA=%d,%d,%d,%d want %d,%d,%d,%d", what, bad, W * H, fx, fy,
                 g[0], g[1], g[2], g[3], want[0], want[1], want[2], want[3]);
            rc = 7;
        } else STEP("%s PASS (%u pixels)", what, W * H);
    }
    STEP("[cbuf] %s (rc=%d)", rc ? "FAIL" : "PASS", rc);
    return rc;
}

// --scene: SceneKit's draw shape without SceneKit (its first frame hangs the GPU at a garbage VA, shadows off too;
// --cbuf showed BTI constant pulls are fine). SceneKit's floor/box draws use a vertex descriptor of float3 position +
// float3 normal (-> 3DSTATE_VF_COMPONENT_PACKING 0x77, VF_SGVS_2), an indexed draw (16-bit INDEX_BUFFER), a
// constant-buffer matrix and a depth buffer. Passes, each adding one feature, so the first that hangs names it:
// (a) stage_in fetch, non-indexed; (b) + indexed; (c) + depth test/write. A camera-facing quad coloured
// normal * 0.5 + 0.5 (= 128,128,255 inside), rotated by `ang` in the matrix; clear colour outside. IRISXE_SCENE=a|b|c
// picks passes. Seed 0: 128x128, angle 0; random: size 16..512, angle 0..360 (the quad stays inside the target).
static const char *kSceneSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct VIn { float3 pos [[attribute(0)]]; float3 nrm [[attribute(1)]]; };\n"
    "struct VOut { float4 pos [[position]]; float3 col; };\n"
    "vertex VOut vscene(VIn in [[stage_in]], constant float4x4 &m [[buffer(0)]]) {\n"
    "  VOut o; o.pos = m * float4(in.pos, 1); o.col = in.nrm * 0.5 + 0.5; return o;\n"
    "}\n"
    "fragment float4 fscene(VOut in [[stage_in]]) { return float4(in.col, 1); }\n";

static int runScene(id<MTLDevice> dev) {
    const uint32_t W = (uint32_t)pick(128, 16, 512), H = (uint32_t)pick(128, 16, 512);
    const float ang = gSeed ? (float)(rnd32() % 360) * 3.14159265f / 180.f : 0.f;
    const char *only = getenv("IRISXE_SCENE");
    STEP("[scene] %ux%u angle %.0f passes %s", W, H, ang * 180.f / 3.14159265f, only ? only : "a,b,c");
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSceneSrc] options:nil error:&err];
    if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
    // quad of half-size 0.5 (fits the [-1,1] square at any angle), z = 0.5, normal +z; 24-byte interleaved vertices
    const float s = 0.5f;
    float vtx[4][6] = {{-s, -s, 0.5f, 0, 0, 1}, {s, -s, 0.5f, 0, 0, 1}, {-s, s, 0.5f, 0, 0, 1}, {s, s, 0.5f, 0, 0, 1}};
    float tri[6][6];
    static const uint16_t kIdx[6] = {0, 1, 2, 2, 1, 3};
    for (int i = 0; i < 6; i++) memcpy(tri[i], vtx[kIdx[i]], sizeof(tri[i]));
    id<MTLBuffer> vbI = [dev newBufferWithBytes:vtx length:sizeof(vtx) options:MTLResourceStorageModeShared];
    id<MTLBuffer> vbT = [dev newBufferWithBytes:tri length:sizeof(tri) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ib = [dev newBufferWithBytes:kIdx length:sizeof(kIdx) options:MTLResourceStorageModeShared];
    simd_float4x4 m = matrix_identity_float4x4;   // rotation about z (column-major)
    m.columns[0] = simd_make_float4(cosf(ang), sinf(ang), 0, 0);
    m.columns[1] = simd_make_float4(-sinf(ang), cosf(ang), 0, 0);
    MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[0].format = MTLVertexFormatFloat3; vd.attributes[0].offset = 0; vd.attributes[0].bufferIndex = 1;
    vd.attributes[1].format = MTLVertexFormatFloat3; vd.attributes[1].offset = 12; vd.attributes[1].bufferIndex = 1;
    vd.layouts[1].stride = 24;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const char *names = "abc";
    int rc = 0;
    for (int p = 0; p < 3; p++) {
        if (only && !strchr(only, names[p])) continue;
        const BOOL depth = p == 2, indexed = p >= 1;
        char what[32];
        snprintf(what, sizeof what, "[scene %c]", names[p]);
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vscene"];
        pd.fragmentFunction = [lib newFunctionWithName:@"fscene"];
        pd.vertexDescriptor = vd;
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        if (depth) pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pso) { STEP("%s FAIL: pipeline %s", what, err.localizedDescription.UTF8String); return 4; }
        id<MTLDepthStencilState> dss = nil;
        id<MTLTexture> dt = nil;
        if (depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionLess;
            dd.depthWriteEnabled = YES;
            dss = [dev newDepthStencilStateWithDescriptor:dd];
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                         width:W height:H mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModePrivate;
            dt = [dev newTextureWithDescriptor:td];
        }
        // renderOne has no depth attachment, so this pass is encoded here (same shape: clear, draw, blit to a buffer)
        MTLTextureDescriptor *cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:W height:H mipmapped:NO];
        cd.usage = MTLTextureUsageRenderTarget;
        cd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> rt = [dev newTextureWithDescriptor:cd];
        id<MTLBuffer> rb = [dev newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
        memset(rb.contents, 0xAB, W * H * 4);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        __block volatile int done = 0;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ done = 1; }];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        if (depth) {
            rp.depthAttachment.texture = dt;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.clearDepth = 1.0;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        }
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        if (dss) [enc setDepthStencilState:dss];
        [enc setVertexBytes:&m length:sizeof(m) atIndex:0];
        [enc setVertexBuffer:indexed ? vbI : vbT offset:0 atIndex:1];
        if (indexed)
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                           indexBuffer:ib indexBufferOffset:0];
        else
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        [enc endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(W, H, 1) toBuffer:rb destinationOffset:0
          destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
        [blit endEncoding];
        waitCB(cb, &done, what);
        // inside: the quad's inner circle (radius 0.45 of half-size, so any rotation covers it); outside: the corners
        const uint8_t *px = (const uint8_t *)rb.contents;
        uint32_t badIn = 0, badOut = 0, nIn = 0, nOut = 0;
        for (uint32_t y = 0; y < H; y++)
            for (uint32_t x = 0; x < W; x++) {
                float nx = (x + 0.5f) / W * 2 - 1, ny = (y + 0.5f) / H * 2 - 1, r = sqrtf(nx * nx + ny * ny);
                const uint8_t *g = px + (y * W + x) * 4;
                if (r < 0.45f) {
                    nIn++;
                    badIn += abs(g[0] - 128) > 2 || abs(g[1] - 128) > 2 || g[2] < 253;
                } else if (r > 0.75f) {   // the quad's corners reach 0.707
                    nOut++;
                    badOut += g[0] > 2 || g[1] > 2 || g[2] > 2;
                }
            }
        const uint8_t *c = px + ((H / 2) * W + W / 2) * 4;
        if (badIn || badOut || !nIn) {
            STEP("%s FAIL: inside %u/%u wrong, outside %u/%u wrong; centre RGBA=%d,%d,%d,%d", what, badIn, nIn, badOut, nOut,
                 c[0], c[1], c[2], c[3]);
            rc = 7;
        } else STEP("%s PASS (inside %u, outside %u px)", what, nIn, nOut);
    }
    STEP("[scene] %s (rc=%d)", rc ? "FAIL" : "PASS", rc);
    return rc;
}

static id<MTLDevice> intelDevice(void) {
    STEP("enumerating Metal devices...");
    id<MTLDevice> dev = nil;
    for (id<MTLDevice> d in MTLCopyAllDevices())
        if ([d.name containsString:@"Intel"] || [d.name containsString:@"Iris"]) dev = d;
    if (dev) STEP("device \"%s\" (registryID=0x%llx)", dev.name.UTF8String, (unsigned long long)dev.registryID);
    else STEP("FAIL: no Intel Metal device");
    return dev;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        initSeed();
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--blend")) {
                id<MTLDevice> d = intelDevice();
                return d ? runBlend(d) : 2;
            }
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--formats")) {
                id<MTLDevice> d = intelDevice();
                return d ? runFormats(d) : 2;
            }
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--sizes")) {
                id<MTLDevice> d = intelDevice();
                return d ? runSizes(d) : 2;
            }
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--mips")) {
                id<MTLDevice> d = intelDevice();
                return d ? runMips(d) : 2;
            }
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--stencil")) {
                id<MTLDevice> d = intelDevice();
                return d ? runStencil(d) : 2;
            }
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--scene")) {
                id<MTLDevice> d = intelDevice();
                return d ? runScene(d) : 2;
            }
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--cbuf")) {
                id<MTLDevice> d = intelDevice();
                return d ? runCbuf(d) : 2;
            }
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--msaa")) {
                id<MTLDevice> d = intelDevice();
                return d ? runMsaa(d) : 2;
            }
        for (int k = 1; k < argc; k++)
            if (!strcmp(argv[k], "--full")) {
                STEP("enumerating Metal devices...");
                id<MTLDevice> fdev = nil;
                for (id<MTLDevice> d in MTLCopyAllDevices())
                    if ([d.name containsString:@"Intel"] || [d.name containsString:@"Iris"]) fdev = d;
                if (!fdev) { STEP("FAIL: no Intel Metal device"); return 2; }
                STEP("device \"%s\" (registryID=0x%llx)", fdev.name.UTF8String, (unsigned long long)fdev.registryID);
                return runFull(fdev);
            }
        const char *xlatDir = NULL; int findOnly = 0, doDump = 0;
        if (argc > 2 && (!strcmp(argv[1], "--xlat") || !strcmp(argv[1], "--find-only") || !strcmp(argv[1], "--dump"))) {
            findOnly = strcmp(argv[1], "--xlat") != 0; doDump = !strcmp(argv[1], "--dump"); xlatDir = argv[2];
        }
        int noClear = 0;
        for (int k = 1; k < argc; k++) { if (!strcmp(argv[k], "--force")) gForce = 1; if (!strcmp(argv[k], "--noclear")) noClear = 1; }
        const uint32_t W = 64, H = 64;

        STEP("enumerating Metal devices...");
        id<MTLDevice> dev = nil;
        for (id<MTLDevice> d in MTLCopyAllDevices())
            if ([d.name containsString:@"Intel"] || [d.name containsString:@"Iris"]) dev = d;
        if (!dev) dev = MTLCreateSystemDefaultDevice();
        if (!dev) { STEP("FAIL: no Metal device"); return 2; }
        STEP("device \"%s\" (registryID=0x%llx)", dev.name.UTF8String, (unsigned long long)dev.registryID);

        NSError *err = nil;
        STEP("compiling vertex+fragment shaders (Apple stock compiler -> Gen11 ISA)...");
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&err];
        if (!lib) { STEP("FAIL: compile: %s", err.localizedDescription.UTF8String); return 3; }
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vmain"];
        pd.fragmentFunction = [lib newFunctionWithName:@"fmain"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        STEP("creating render pipeline state...");
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pso) { STEP("FAIL: pipeline: %s", err.localizedDescription.UTF8String); return 4; }
        STEP("render pipeline ok");

        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                    width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        id<MTLBuffer> rb = [dev newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
        if (!tex || !rb) { STEP("FAIL: texture/buffer alloc"); return 5; }

        int finalRC = 8;
        for (int pass = 0; pass < 2; pass++) {
            memset(rb.contents, 0xAB, W * H * 4);     // sentinel

            if (xlatDir && (!findOnly || doDump)) {   // pre-encode patch (compiler-output caches etc.)
                STEP("[pass %d] pre-encode ISA patch...", pass);
                int pt = 0, h = patchAll(xlatDir, 1, &pt);
                STEP("[pass %d] pre-encode: %d match(es), %d overwritten", pass, h, pt);
            }

            id<MTLCommandBuffer> cb = [q commandBuffer];
            __block volatile int completed = 0;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> _){ completed = 1; }];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
            rp.colorAttachments[0].texture = tex;
            // --noclear: skip the hardware clear (loadAction=Clear likely pulls in a Metal-internal clear PS that
            // isn't translated and faults). DontCare leaves the background undefined but needs only our VS/PS.
            rp.colorAttachments[0].loadAction = noClear ? MTLLoadActionDontCare : MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);  // blue
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            STEP("[pass %d] encoding render pass (triangle)...", pass);
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:pso];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(W, H, 1) toBuffer:rb destinationOffset:0
                destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
            [blit endEncoding];

            if (xlatDir) {                            // post-encode patch (the instruction heap copy)
                STEP("[pass %d] post-encode ISA patch...", pass);
                int pt = 0, h = patchAll(xlatDir, (!findOnly || doDump), &pt);
                STEP("[pass %d] post-encode: %d match(es), %d overwritten", pass, h, pt);
                if (doDump) { dumpRenderState(); classifyInstBase(xlatDir); }
                if (findOnly) { STEP("find-only/dump: exiting before commit (no dispatch)"); return h ? 0 : 1; }
            }

            STEP("[pass %d] commit + poll up to 6s...", pass);
            [cb commit];
            for (int ms = 0; ms < 6000 && !completed; ms += 50) usleep(50 * 1000);
            const char *st = cb.status==4?"Completed":cb.status==5?"Error":cb.status==3?"Scheduled":"?";
            STEP("[pass %d] cb.status=%ld(%s) completed=%d GPUstart=%.6f GPUend=%.6f", pass, (long)cb.status, st,
                 completed, cb.GPUStartTime, cb.GPUEndTime);
            if (cb.error) STEP("[pass %d] cb.error: %s", pass, cb.error.localizedDescription.UTF8String);

            uint8_t *px = (uint8_t *)rb.contents;
            uint8_t *c = px + ((H/2) * W + (W/2)) * 4;        // center (inside triangle -> red)
            uint8_t *tl = px + (2 * W + 2) * 4;               // top-left corner (outside -> blue)
            STEP("[pass %d] center RGBA=%d,%d,%d,%d  corner RGBA=%d,%d,%d,%d", pass,
                 c[0], c[1], c[2], c[3], tl[0], tl[1], tl[2], tl[3]);
            int untouched = (c[0]==0xAB && c[1]==0xAB && c[2]==0xAB);
            int centerRed = c[0] > 0x80 && c[2] < 0x40;
            int cornerBlue = tl[2] > 0x80 && tl[0] < 0x40;
            if (untouched) { STEP("[pass %d] GPU did NOT write the texture (all sentinel).", pass); if (finalRC) finalRC = 8; }
            else if (centerRed && (cornerBlue || noClear)) { STEP("[pass %d] PASS: GPU rendered the triangle%s.", pass, noClear ? " (center=red; no-clear, corner undefined)" : " correctly"); finalRC = 0; }
            else { STEP("[pass %d] RAN but WRONG: center/corner colors off (shader ISA?).", pass); if (finalRC) finalRC = 7; }
        }
        STEP("done (rc=%d)", finalRC);
        return finalRC;
    }
}
