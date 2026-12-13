// isapatch.h — shared Gen11->Gen12 ISA in-place patch + inspection helpers for the IrisXe test tools.
// See re/diag-accel21/README.md. Patches the compiled Gen11 kernel(s) in THIS process's GPU-mapped memory with the
// verified Gen12 translation, in place, only where there is trailing zero room (never spills into live data).
#import <mach/mach.h>
#import <mach/mach_vm.h>
#include <dirent.h>
#ifndef ISAPATCH_STEP
#error "define ISAPATCH_STEP(fmt,...) before including isapatch.h"
#endif
#define STEP ISAPATCH_STEP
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

#undef STEP
