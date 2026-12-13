/* INTEL_DEBUG support from Mesa src/intel/dev/intel_debug.c without its NIR
 * dependency. gentool never enables debug flags, so they stay all-zero. */
#include "dev/intel_debug.h"

BITSET_WORD intel_debug[BITSET_WORDS(INTEL_DEBUG_MAX)];

void process_intel_debug_variable(void)
{
}
