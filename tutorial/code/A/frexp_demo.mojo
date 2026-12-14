# frexp splits x into f * 2^e with f in [0.5, 1), also for subnormals.

from std.math import frexp


def show(x: Float64):
    var t = frexp(x)
    print("x =", x, " f =", t[0], " e =", Int(t[1]))


def main():
    show(6.0)  # 0.75 * 2^3
    show(0.1)
    show(2.2250738585072014e-308)  # 2^-1022 = 0.5 * 2^-1021
    show(4e-320)  # subnormal
    show(5e-324)  # 2^-1074 = 0.5 * 2^-1073
    show(0.0)
