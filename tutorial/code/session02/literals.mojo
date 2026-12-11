# Arithmetic with literals is exact.  It is computed by the compiler, and
# the result is rounded once, when it becomes a value of a machine type.


def main():
    print("0.1 + 0.2 == 0.3:        ", 0.1 + 0.2 == 0.3)
    print("(1 / 3) * 3 == 1:        ", (1 / 3) * 3 == 1)
    print("(1.0 + 1e-20) - 1.0:     ", (1.0 + 1e-20) - 1.0)
    print("1e308 * 10.0 / 10.0:     ", 1e308 * 10.0 / 10.0)
    print("7 / 2:                   ", 7 / 2)

    var a = 0.1
    var b = 0.2
    var one = 1.0
    var big = 1e308
    var seven = 7
    print("a + b == 0.3:            ", a + b == 0.3)
    print("(one + 1e-20) - one:     ", (one + 1e-20) - one)
    print("big * 10.0 / 10.0:       ", big * 10.0 / 10.0)
    print("seven / 2:               ", seven / 2)
