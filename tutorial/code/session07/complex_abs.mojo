# The abs of std.complex hides the builtin abs.

from std.complex import ComplexFloat64, abs


def main():
    print(abs(ComplexFloat64(3, 4)))
    print(abs(Float64(-2.5)))
