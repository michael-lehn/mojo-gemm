/* The functions of libmblas with the declarations of the reference CBLAS
   (netlib): int for lengths and strides, size_t for indices, void * for
   complex numbers. */
#ifndef MBLAS_CBLAS_H
#define MBLAS_CBLAS_H

#include <stddef.h>

#define CBLAS_INDEX size_t

void
cblas_dswap(int n, double *x, int incX, double *y, int incY);
void
cblas_dscal(int n, double alpha, double *x, int incX);
void
cblas_dcopy(int n, const double *x, int incX, double *y, int incY);
void
cblas_daxpy(int n, double alpha, const double *x, int incX, double *y,
            int incY);
double
cblas_ddot(int n, const double *x, int incX, const double *y, int incY);
double
cblas_dnrm2(int n, const double *x, int incX);
double
cblas_dasum(int n, const double *x, int incX);
CBLAS_INDEX
cblas_idamax(int n, const double *x, int incX);

void
cblas_zaxpy(int n, const void *alpha, const void *x, int incX, void *y,
            int incY);
void
cblas_zscal(int n, const void *alpha, void *x, int incX);
void
cblas_zdscal(int n, double alpha, void *x, int incX);
void
cblas_zdotu_sub(int n, const void *x, int incX, const void *y, int incY,
                void *dotu);
void
cblas_zdotc_sub(int n, const void *x, int incX, const void *y, int incY,
                void *dotc);
double
cblas_dznrm2(int n, const void *x, int incX);
double
cblas_dzasum(int n, const void *x, int incX);
CBLAS_INDEX
cblas_izamax(int n, const void *x, int incX);

#endif
