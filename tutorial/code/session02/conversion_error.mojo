# Mojo never converts an Int implicitly to a Float64.


def zeta2(n: Int) -> Float64:
    var s = 0.0
    for k in range(1, n + 1):
        s += 1.0 / (k * k)
    return s


def main():
    print(zeta2(1000))
