/* An offset as an integer, and the same offset added to a pointer. */
#include <stddef.h>

ptrdiff_t
offset(ptrdiff_t a, ptrdiff_t b, ptrdiff_t c, ptrdiff_t inc)
{
    return a * inc + b * inc + c * inc;
}

double *
pointer(double *p, ptrdiff_t a, ptrdiff_t b, ptrdiff_t c, ptrdiff_t inc)
{
    return p + a * inc + b * inc + c * inc;
}
