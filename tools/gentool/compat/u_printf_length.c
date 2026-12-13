/* u_printf_length from Mesa src/util/u_printf.c (MIT), without the rest of
 * that file, which pulls in NIR. Returns the formatted length excluding the
 * terminating NUL; the caller's va_list is left untouched. */
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

size_t u_printf_length(const char *fmt, va_list untouched_args)
{
   char junk;
   va_list args;
   va_copy(args, untouched_args);
   int size = vsnprintf(&junk, 1, fmt, args);
   va_end(args);
   return size < 0 ? 0 : (size_t)size;
}
