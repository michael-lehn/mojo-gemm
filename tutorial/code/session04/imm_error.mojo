# Writing through a ImmPtrFloat64.

from blas import ImmPtrFloat64


def zero(n: Int, x: ImmPtrFloat64, incX: Int):
    for i in range(n):
        x[unsafe_offset=i * incX] = 0.0


def main():
    pass
