! BLAS Level 1 from Fortran: the same tests as test_cblas.c
program test_fblas
   implicit none
   double precision, external :: ddot, dnrm2
   integer, external :: idamax, izamax
   complex(kind=8), external :: zdotu, zdotc
   double precision :: x(4) = [1d0, 2d0, 3d0, 4d0]
   double precision :: y(4) = [10d0, 20d0, 30d0, 40d0]
   double precision :: v(4) = [3d0, -7d0, 7d0, 4d0]
   complex(kind=8) :: a(2), b(2)

   a = [(1d0, 2d0), (3d0, -1d0)]
   b = [(2d0, -1d0), (1d0, 1d0)]

   print '(a, f0.1)', 'ddot            = ', ddot(4, x, 1, y, 1)
   print '(a, f0.1)', 'ddot, incx=-1   = ', ddot(4, x, -1, y, 1)
   call daxpy(2, 2d0, x, 2, y, -1)
   print '(a, 4f6.1)', 'y               = ', y
   print '(a, f0.1)', 'dnrm2           = ', dnrm2(2, v, 3)
   print '(a, i0)', 'idamax          = ', idamax(4, v, 1)
   print '(a, i0)', 'idamax, n=0     = ', idamax(0, v, 1)
   print '(a, 2f6.1)', 'zdotu           = ', zdotu(2, a, 1, b, 1)
   print '(a, 2f6.1)', 'zdotc           = ', zdotc(2, a, 1, b, 1)
   print '(a, i0)', 'izamax          = ', izamax(2, a, 1)
end program test_fblas
