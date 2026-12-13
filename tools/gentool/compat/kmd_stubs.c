/* gentool only needs static device info for a platform name; these are the
 * Linux kernel-driver (i915/xe) query paths of intel_device_info.c, which
 * are never reached when no DRM fd is opened. EU topology is irrelevant to
 * instruction validation. */
#include <stdbool.h>
#include <stdint.h>

struct intel_device_info;

bool intel_device_info_i915_query_regions(struct intel_device_info *devinfo,
                                          int fd, bool update)
{
   (void)devinfo; (void)fd; (void)update;
   return false;
}

bool intel_device_info_i915_update_from_masks(struct intel_device_info *devinfo,
                                              uint32_t slice_mask,
                                              uint32_t subslice_mask,
                                              uint32_t n_eus)
{
   (void)devinfo; (void)slice_mask; (void)subslice_mask; (void)n_eus;
   return true;
}

bool intel_device_info_xe_query_regions(int fd, struct intel_device_info *devinfo,
                                        bool update)
{
   (void)fd; (void)devinfo; (void)update;
   return false;
}
