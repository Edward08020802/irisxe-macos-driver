// Extract all images from the dyld shared cache using Apple's dsc_extractor.bundle.
#include <dlfcn.h>
#include <stdio.h>

typedef int (*extract_fn)(const char *cache, const char *out, void (^progress)(unsigned, unsigned));

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s <cache> <outdir>\n", argv[0]); return 1; }
    void *h = dlopen("/usr/lib/dsc_extractor.bundle", RTLD_LAZY);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    extract_fn f = (extract_fn)dlsym(h, "dyld_shared_cache_extract_dylibs_progress");
    if (!f) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    int r = f(argv[1], argv[2], ^(unsigned c, unsigned t) { if (c % 200 == 0) fprintf(stderr, "%u/%u\n", c, t); });
    fprintf(stderr, "result %d\n", r);
    return r;
}
