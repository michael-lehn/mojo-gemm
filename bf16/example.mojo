# C = A B for bfloat16 matrices with gemm_bf16, compared with a simple
# triple loop in float32.
#
#   pixi run mojo build -O3 bf16/example.mojo -o example && ./example

from std.random import random_float64

from gemm_bf16 import Workspace, gemm_bf16


def main():
    var m = 100
    var n = 80
    var k = 60

    # column major: element (i, j) of an m x n matrix at index i + j*m
    var A = List[BFloat16](length=m * k, fill=0)
    var B = List[BFloat16](length=k * n, fill=0)
    var C = List[BFloat16](length=m * n, fill=0)
    for i in range(m * k):
        A[i] = BFloat16(random_float64(-1, 1))
    for i in range(k * n):
        B[i] = BFloat16(random_float64(-1, 1))

    var ws = Workspace()
    var Ap = A.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var Bp = B.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var Cp = C.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    gemm_bf16(m, n, k, 1.0, Ap, 1, m, Bp, 1, k, 0.0, Cp, 1, m, ws)

    # error of C(i, j) relative to sum_l |A(i, l) B(l, j)|
    var max_err: Float32 = 0
    for i in range(m):
        for j in range(n):
            var s: Float32 = 0
            var s_abs: Float32 = 0
            for l in range(k):
                var p = Float32(A[i + l * m]) * Float32(B[l + j * k])
                s += p
                s_abs += abs(p)
            max_err = max(max_err, abs(Float32(C[i + j * m]) - s) / s_abs)
    print("C(0, 0) =", C[0], "  max. relative error:", max_err)
    # The pointers Ap, Bp, Cp do not keep the lists alive.  This ends the
    # lifetimes of the lists here, after every use through the pointers.
    _ = A^
    _ = B^
    _ = C^
