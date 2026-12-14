# The three fields of a Float64: sign, biased exponent, fraction.

from std.utils.numerics import inf, nan


def show(x: Float64):
    var bits = x.to_bits[DType.uint64]()
    var sign = bits >> 63
    var exponent = (bits >> 52) & 0x7FF
    var fraction = bits & 0xFFFFFFFFFFFFF
    print(sign, exponent, hex(fraction), x)


def main():
    print("sign exponent fraction value")
    show(1.0)
    show(-6.0)  # -1.5 * 2^2
    show(0.1)
    show(2.2250738585072014e-308)  # 2^-1022, the smallest normal number
    show(2.225073858507201e-308)  # the largest subnormal number
    show(5e-324)  # 2^-1074, the smallest subnormal number
    show(0.0)
    show(-0.0)
    show(inf[DType.float64]())
    show(nan[DType.float64]())
