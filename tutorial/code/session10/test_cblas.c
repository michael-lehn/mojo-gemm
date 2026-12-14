#include <complex.h>
#include <stdio.h>

#include "cblas.h"

static void
print_vector(const char *name, int n, const double *x)
{
    printf("%-16s=", name);
    for (int i = 0; i < n; ++i) {
	printf(" %g", x[i]);
    }
    printf("\n");
}

int
main()
{
    double x[4] = {1, 2, 3, 4};
    double y[4] = {10, 20, 30, 40};

    printf("ddot            = %g\n", cblas_ddot(4, x, 1, y, 1));
    printf("ddot, incX=-1   = %g\n", cblas_ddot(4, x, -1, y, 1));

    /* y(0:1) with stride -1, x(0:1) with stride 2 */
    cblas_daxpy(2, 2.0, x, 2, y, -1);
    print_vector("y", 4, y);

    double v[4] = {3, -7, 7, 4};
    printf("dnrm2           = %g\n", cblas_dnrm2(2, v, 3));
    printf("dnrm2, incX=-3  = %g\n", cblas_dnrm2(2, v, -3));
    printf("idamax          = %zu\n", cblas_idamax(4, v, 1));
    printf("idamax, n=0     = %zu\n", cblas_idamax(0, v, 1));
    printf("idamax, incX=-1 = %zu\n", cblas_idamax(4, v, -1));

    double complex a[2] = {1 + 2 * I, 3 - I};
    double complex b[2] = {2 - I, 1 + I};
    double complex dotu, dotc;
    cblas_zdotu_sub(2, a, 1, b, 1, &dotu);
    cblas_zdotc_sub(2, a, 1, b, 1, &dotc);
    printf("zdotu           = %g%+gi\n", creal(dotu), cimag(dotu));
    printf("zdotc           = %g%+gi\n", creal(dotc), cimag(dotc));
    printf("izamax          = %zu\n", cblas_izamax(2, a, 1));

    double complex alpha = I;
    cblas_zaxpy(2, &alpha, a, 1, b, 1);
    printf("b               = %g%+gi %g%+gi\n", creal(b[0]), cimag(b[0]),
           creal(b[1]), cimag(b[1]));
}
