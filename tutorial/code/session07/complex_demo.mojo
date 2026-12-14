# Complex numbers: ComplexFloat64 is ComplexSIMD[DType.float64, 1].

from std.complex import ComplexFloat64


def main():
    var z = ComplexFloat64(1, 2)
    var w = ComplexFloat64(3, -1)
    print("z =", z, " w =", w)
    print("z + w =", z + w, " z - w =", z - w)
    print("z * w =", z * w, " z / w =", z / w)
    print("-z =", -z, " conj(z) =", z.conj())
    print("2 z =", 2.0 * z, " z 2 =", z * 2.0)
    print("Re z =", z.re, " Im z =", z.im)
    print("|w| =", w.norm(), " |w|^2 =", w.squared_norm())
    print("z == w:", z == w)
