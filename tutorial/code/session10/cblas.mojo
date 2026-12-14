# The C interface of BLAS (CBLAS), double precision, real and complex: the
# functions of netlib.mojo, exported with the names and the calling
# convention of C.  int is Int32, CBLAS_INDEX is size_t.
#
#   mojo build --emit object -I ../session08 cblas.mojo -o cblas.o

import netlib
from std.complex import ComplexFloat64

# double *, const double *, and the same for complex numbers (void * in
# the C header)
comptime Ptr = MutPointer[Float64, MutUntrackedOrigin]
comptime ImmPtr = ImmPointer[Float64, ImmUntrackedOrigin]
comptime ZPtr = MutPointer[ComplexFloat64, MutUntrackedOrigin]
comptime ImmZPtr = ImmPointer[ComplexFloat64, ImmUntrackedOrigin]

# --- real ------------------------------------------------------------------


@export
def cblas_dswap(n: Int32, x: Ptr, incX: Int32, y: Ptr, incY: Int32) abi("C"):
    netlib.swap(Int(n), x, Int(incX), y, Int(incY))


@export
def cblas_dscal(n: Int32, alpha: Float64, x: Ptr, incX: Int32) abi("C"):
    netlib.scal(Int(n), alpha, x, Int(incX))


@export
def cblas_dcopy(n: Int32, x: ImmPtr, incX: Int32, y: Ptr, incY: Int32) abi("C"):
    netlib.copy(Int(n), x, Int(incX), y, Int(incY))


@export
def cblas_daxpy(
    n: Int32, alpha: Float64, x: ImmPtr, incX: Int32, y: Ptr, incY: Int32
) abi("C"):
    netlib.axpy(Int(n), alpha, x, Int(incX), y, Int(incY))


@export
def cblas_ddot(
    n: Int32, x: ImmPtr, incX: Int32, y: ImmPtr, incY: Int32
) abi("C") -> Float64:
    return netlib.dot(Int(n), x, Int(incX), y, Int(incY))


@export
def cblas_dnrm2(n: Int32, x: ImmPtr, incX: Int32) abi("C") -> Float64:
    return netlib.nrm2(Int(n), x, Int(incX))


@export
def cblas_dasum(n: Int32, x: ImmPtr, incX: Int32) abi("C") -> Float64:
    return netlib.asum(Int(n), x, Int(incX))


# index from 0; 0 also if there is no element, as in the reference CBLAS
@export
def cblas_idamax(n: Int32, x: ImmPtr, incX: Int32) abi("C") -> UInt:
    return UInt(max(netlib.iamax(Int(n), x, Int(incX)), 0))


# --- complex ---------------------------------------------------------------


# complex scalars are passed by address
@export
def cblas_zaxpy(
    n: Int32, alpha: ImmZPtr, x: ImmZPtr, incX: Int32, y: ZPtr, incY: Int32
) abi("C"):
    netlib.axpy(Int(n), alpha[], x, Int(incX), y, Int(incY))


@export
def cblas_zscal(n: Int32, alpha: ImmZPtr, x: ZPtr, incX: Int32) abi("C"):
    netlib.scal(Int(n), alpha[], x, Int(incX))


@export
def cblas_zdscal(n: Int32, alpha: Float64, x: ZPtr, incX: Int32) abi("C"):
    netlib.scal(Int(n), alpha, x, Int(incX))


# complex results, too: they go to the address in the last argument, hence
# the suffix _sub
@export
def cblas_zdotu_sub(
    n: Int32, x: ImmZPtr, incX: Int32, y: ImmZPtr, incY: Int32, dotu: ZPtr
) abi("C"):
    dotu[] = netlib.dotu(Int(n), x, Int(incX), y, Int(incY))


@export
def cblas_zdotc_sub(
    n: Int32, x: ImmZPtr, incX: Int32, y: ImmZPtr, incY: Int32, dotc: ZPtr
) abi("C"):
    dotc[] = netlib.dotc(Int(n), x, Int(incX), y, Int(incY))


@export
def cblas_dznrm2(n: Int32, x: ImmZPtr, incX: Int32) abi("C") -> Float64:
    return netlib.nrm2(Int(n), x, Int(incX))


@export
def cblas_dzasum(n: Int32, x: ImmZPtr, incX: Int32) abi("C") -> Float64:
    return netlib.asum(Int(n), x, Int(incX))


@export
def cblas_izamax(n: Int32, x: ImmZPtr, incX: Int32) abi("C") -> UInt:
    return UInt(max(netlib.iamax(Int(n), x, Int(incX)), 0))
