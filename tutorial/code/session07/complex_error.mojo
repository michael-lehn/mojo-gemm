# What ComplexFloat64 does not offer.

from std.complex import ComplexFloat64


def main():
    var s = ComplexFloat64(0, 0)
    var z = ComplexFloat64(1, 2)
    s += z
    print(z + 1.0)
    print(abs(z))
