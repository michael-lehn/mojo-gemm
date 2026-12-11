# Building strings for output.

from std.math import pi


def main():
    var n = 1000
    var s = String("n = ", n, ", pi = ", pi)
    print(s)
    print("n = " + String(n))
    print("{} and {}".format(n, pi))
    print("{1} and {0}, again {1}".format(n, pi))
    print("pi rounded:", round(pi, 3))
    print("a", "b", "c", sep="")
    var name = String("micro kernel")
    print(name[byte=0:5])
