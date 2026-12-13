// Module info Xcode generates for a Lilu plugin (MODULE_START/STOP = <PRODUCT_NAME>_kern_start/_kern_stop, from
// ext/lilu/Lilu/Library/plugin_start.cpp).
#include <mach/mach_types.h>

extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);
extern kern_return_t IrisXeAccel_kern_start(kmod_info_t *ki, void *data);
extern kern_return_t IrisXeAccel_kern_stop(kmod_info_t *ki, void *data);

__attribute__((visibility("default"))) KMOD_EXPLICIT_DECL(org.irisxemetal.IrisXeAccel, "1.0.0", _start, _stop)
__private_extern__ kmod_start_func_t *_realmain = IrisXeAccel_kern_start;
__private_extern__ kmod_stop_func_t *_antimain = IrisXeAccel_kern_stop;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
