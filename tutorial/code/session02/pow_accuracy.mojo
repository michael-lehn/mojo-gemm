# x ** 0.5 compared with sqrt(x) and exp(0.5 log x).

from std.math import exp, log, sqrt


def main():
    for x in [2.0, 3.0, 10.0]:
        print(x, sqrt(x), x**0.5, exp(0.5 * log(x)))
