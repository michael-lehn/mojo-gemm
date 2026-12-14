# scalbn, hypot and the absolute value of a complex number, written with
# the bits of IEEE 754 numbers.  Import it qualified: import fp.

from std.complex import ComplexSIMD
from std.math import frexp, sqrt
from std.utils.numerics import FPUtils, inf, isinf, isnan, max_finite, nan


def _pow2[
    dtype: DType, width: SIMDLength
](k: SIMD[DType.int32, width]) -> SIMD[
    dtype, width
] where dtype.is_floating_point():
    """2^k from the bits, only for k in the normal range emin..emax."""
    comptime U = FPUtils[dtype].uint_type
    comptime bias = FPUtils[dtype].exponent_bias()
    comptime mant = FPUtils[dtype].mantissa_width()
    return SIMD[dtype, width](
        from_bits=(k + Int32(bias)).cast[U]() << SIMD[U, width](mant)
    )


def scalbn[
    dtype: DType, width: SIMDLength, //
](x: SIMD[dtype, width], n: SIMD[DType.int32, width]) -> SIMD[
    dtype, width
] where dtype.is_floating_point():
    """x * 2^n, rounded once, for every n (as musl's scalbn)."""
    comptime I = SIMD[DType.int32, width]
    comptime emax = FPUtils[dtype].exponent_bias()  # 1023 for Float64
    comptime emin = 1 - emax  # -1022
    comptime p = FPUtils[dtype].mantissa_width() + 1  # 53 digits
    var y = x
    var k = n
    comptime for _ in range(2):
        # too large: multiply by 2^emax, which is exact or overflows
        var big = k.gt(I(emax))
        y = big.select(y * _pow2[dtype](I(emax)), y)
        k = big.select(k - I(emax), k)
        # too small: multiply by 2^(emin + p), exact if |y| >= 2^-p; if not,
        # k ends below -p, and the result is 0 whatever this rounding did
        var small = k.lt(I(emin))
        y = small.select(y * _pow2[dtype](I(emin + p)), y)
        k = small.select(k - I(emin + p), k)
    # now 2^k is normal, and y * 2^k is the only rounding
    return y * _pow2[dtype](k.clamp(I(emin), I(emax)))


def hypot[
    dtype: DType, width: SIMDLength, //
](x: SIMD[dtype, width], y: SIMD[dtype, width]) -> SIMD[
    dtype, width
] where dtype.is_floating_point():
    """sqrt(x^2 + y^2) without overflow or underflow of the squares."""
    var a = max(abs(x), abs(y))
    var b = min(abs(x), abs(y))
    # a = f * 2^e with f in [0.5, 1)
    var e = frexp(a)[1].cast[DType.int32]()
    # exact: a and b times the same power of two, u in [0.5, 1)
    var u = scalbn(a, -e)
    var v = scalbn(b, -e)
    # only v * v is rounded before the sum, and it is the smaller square
    var r = scalbn(sqrt(u.fma(u, v * v)), e)
    # C99: NaN if x or y is NaN, but +inf if x or y is infinite
    r = (isnan(x) | isnan(y)).select(nan[dtype](), r)
    return (isinf(x) | isinf(y)).select(inf[dtype](), r)


def cabs[
    dtype: DType, length: SIMDLength, //
](z: ComplexSIMD[dtype, length]) -> SIMD[
    dtype, length
] where dtype.is_floating_point():
    """|z|: sqrt(squared_norm()) if that is safe, hypot otherwise."""
    comptime big = max_finite[dtype]()
    comptime tiny = 4 / big  # 2^emin, the smallest normal number
    var sq = z.squared_norm()
    # false for overflow (inf), for underflow, and for NaN
    if all(sq.le(big) & sq.ge(tiny)):
        return sqrt(sq)
    return hypot(z.re, z.im)
