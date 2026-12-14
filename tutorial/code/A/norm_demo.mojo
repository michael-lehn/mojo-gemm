# |z| with norm() of the standard library and with fp.cabs.

import fp
from std.complex import ComplexFloat64, ComplexSIMD
from std.utils.numerics import inf, nan


def show(z: ComplexFloat64):
    print(z.re, z.im, " norm():", z.norm(), " fp.cabs:", fp.cabs(z))


def main():
    show(ComplexFloat64(3.0, 4.0))
    show(ComplexFloat64(3e200, 4e200))
    show(ComplexFloat64(3e-200, 4e-200))
    show(ComplexFloat64(3e-320, 4e-320))
    show(ComplexFloat64(1.7e308, 1.7e308))
    show(ComplexFloat64(inf[DType.float64](), nan[DType.float64]()))
    show(ComplexFloat64(nan[DType.float64](), 1.0))
    # four complex numbers at once
    var z = ComplexSIMD[DType.float64, 4](
        SIMD[DType.float64, 4](3.0, 3e200, 3e-200, 0.0),
        SIMD[DType.float64, 4](4.0, 4e200, 4e-200, 0.0),
    )
    print(z.norm())
    print(fp.cabs(z))
