# The Fortran interface of BLAS, double precision, real and complex: the
# functions of netlib.mojo, exported with the names that gfortran uses
# (lower case, trailing underscore), every argument passed by address.
# INTEGER is Int32 (gfortran's default).
#
#   mojo build --emit object -I ../session08 fblas.mojo -o fblas.o

import netlib
from std.complex import ComplexFloat64

comptime Ptr = MutPointer[Float64, MutUntrackedOrigin]
comptime ImmPtr = ImmPointer[Float64, ImmUntrackedOrigin]
comptime ZPtr = MutPointer[ComplexFloat64, MutUntrackedOrigin]
comptime ImmZPtr = ImmPointer[ComplexFloat64, ImmUntrackedOrigin]
comptime IntPtr = ImmPointer[Int32, ImmUntrackedOrigin]

# --- real ------------------------------------------------------------------


@export
def dswap_(n: IntPtr, x: Ptr, incX: IntPtr, y: Ptr, incY: IntPtr) abi("C"):
    netlib.swap(Int(n[]), x, Int(incX[]), y, Int(incY[]))


@export
def dscal_(n: IntPtr, alpha: ImmPtr, x: Ptr, incX: IntPtr) abi("C"):
    netlib.scal(Int(n[]), alpha[], x, Int(incX[]))


@export
def dcopy_(n: IntPtr, x: ImmPtr, incX: IntPtr, y: Ptr, incY: IntPtr) abi("C"):
    netlib.copy(Int(n[]), x, Int(incX[]), y, Int(incY[]))


@export
def daxpy_(
    n: IntPtr, alpha: ImmPtr, x: ImmPtr, incX: IntPtr, y: Ptr, incY: IntPtr
) abi("C"):
    netlib.axpy(Int(n[]), alpha[], x, Int(incX[]), y, Int(incY[]))


@export
def ddot_(
    n: IntPtr, x: ImmPtr, incX: IntPtr, y: ImmPtr, incY: IntPtr
) abi("C") -> Float64:
    return netlib.dot(Int(n[]), x, Int(incX[]), y, Int(incY[]))


@export
def dnrm2_(n: IntPtr, x: ImmPtr, incX: IntPtr) abi("C") -> Float64:
    return netlib.nrm2(Int(n[]), x, Int(incX[]))


@export
def dasum_(n: IntPtr, x: ImmPtr, incX: IntPtr) abi("C") -> Float64:
    return netlib.asum(Int(n[]), x, Int(incX[]))


# index from 1; 0 if there is no element
@export
def idamax_(n: IntPtr, x: ImmPtr, incX: IntPtr) abi("C") -> Int32:
    return Int32(netlib.iamax(Int(n[]), x, Int(incX[])) + 1)


# --- complex ---------------------------------------------------------------


@export
def zaxpy_(
    n: IntPtr, alpha: ImmZPtr, x: ImmZPtr, incX: IntPtr, y: ZPtr, incY: IntPtr
) abi("C"):
    netlib.axpy(Int(n[]), alpha[], x, Int(incX[]), y, Int(incY[]))


@export
def zscal_(n: IntPtr, alpha: ImmZPtr, x: ZPtr, incX: IntPtr) abi("C"):
    netlib.scal(Int(n[]), alpha[], x, Int(incX[]))


@export
def zdscal_(n: IntPtr, alpha: ImmPtr, x: ZPtr, incX: IntPtr) abi("C"):
    netlib.scal(Int(n[]), alpha[], x, Int(incX[]))


# A COMPLEX*16 function: gfortran returns the result as C returns a double
# _Complex, in two floating-point registers.
@export
def zdotu_(
    n: IntPtr, x: ImmZPtr, incX: IntPtr, y: ImmZPtr, incY: IntPtr
) abi("C") -> ComplexFloat64:
    return netlib.dotu(Int(n[]), x, Int(incX[]), y, Int(incY[]))


@export
def zdotc_(
    n: IntPtr, x: ImmZPtr, incX: IntPtr, y: ImmZPtr, incY: IntPtr
) abi("C") -> ComplexFloat64:
    return netlib.dotc(Int(n[]), x, Int(incX[]), y, Int(incY[]))


@export
def dznrm2_(n: IntPtr, x: ImmZPtr, incX: IntPtr) abi("C") -> Float64:
    return netlib.nrm2(Int(n[]), x, Int(incX[]))


@export
def dzasum_(n: IntPtr, x: ImmZPtr, incX: IntPtr) abi("C") -> Float64:
    return netlib.asum(Int(n[]), x, Int(incX[]))


@export
def izamax_(n: IntPtr, x: ImmZPtr, incX: IntPtr) abi("C") -> Int32:
    return Int32(netlib.iamax(Int(n[]), x, Int(incX[])) + 1)
