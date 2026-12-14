# The absolute value of 3e200 + 4e200i.

from std.complex import ComplexFloat64
from std.math import hypot


def main():
    var z = ComplexFloat64(3e200, 4e200)
    print("norm():", z.norm())
    print("hypot: ", hypot(z.re, z.im))
