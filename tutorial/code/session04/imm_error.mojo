# Writing through a ConstPtr.

from blas import ConstPtr


def zero(n: Int, x: ConstPtr, incX: Int):
    for i in range(n):
        x[unsafe_offset=i * incX] = 0.0


def main():
    pass
