# Test of gemm_bf16 (gemm_bf16.mojo): C <- beta C + alpha A B in bfloat16
# against a float64 product of the same bfloat16 inputs.  Sizes around the
# tile (32) and the k pairs (odd k), row and column major for A, B and C,
# alpha 1 and 2, beta 0, 1 and 0.5.  Tolerance: C is rounded to bfloat16
# (relative 2^-8) once; products and sums are in float32.

from std.random import random_float64, seed

from gemm_bf16 import Workspace, gemm_bf16


def check(m: Int, n: Int, k: Int, alpha: Float32, beta: Float32,
          rowA: Bool, rowB: Bool, rowC: Bool, mut ws: Workspace) -> Bool:
    var A = List[BFloat16](length=m * k, fill=0)
    var B = List[BFloat16](length=k * n, fill=0)
    var C = List[BFloat16](length=m * n, fill=0)
    for i in range(m * k):
        A[i] = BFloat16(random_float64(-1, 1))
    for i in range(k * n):
        B[i] = BFloat16(random_float64(-1, 1))
    for i in range(m * n):
        C[i] = BFloat16(random_float64(-1, 1))
    var C0 = C.copy()
    var iRA = k if rowA else 1
    var iCA = 1 if rowA else m
    var iRB = n if rowB else 1
    var iCB = 1 if rowB else k
    var iRC = n if rowC else 1
    var iCC = 1 if rowC else m
    var Ap = A.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var Bp = B.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var Cp = C.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    gemm_bf16(m, n, k, alpha, Ap, iRA, iCA, Bp, iRB, iCB, beta, Cp, iRC,
              iCC, ws)
    for i in range(m):
        for j in range(n):
            var s = 0.0
            var sa = 0.0
            for l in range(k):
                var p = Float64(A[i * iRA + l * iCA]) * Float64(
                    B[l * iRB + j * iCB]
                )
                s += p
                sa += abs(p)
            var c0 = Float64(C0[i * iRC + j * iCC])
            var expect = Float64(alpha) * s + Float64(beta) * c0
            var bound = Float64(abs(alpha)) * sa + Float64(abs(beta)) * abs(c0)
            var got = Float64(C[i * iRC + j * iCC])
            if abs(got - expect) > 2.0 ** -7 * abs(expect) + 1e-5 * bound + 1e-30:
                print("  WRONG m n k", m, n, k, "alpha", alpha, "beta",
                      beta, "row A B C", rowA, rowB, rowC, "at", i, j,
                      "got", got, "expect", expect)
                return False
    return True


# C with general strides (incRowC = 2, incColC = 2 m + 3): the path of the
# float32 buffer
def check_strided(m: Int, n: Int, k: Int, alpha: Float32, beta: Float32,
                  mut ws: Workspace) -> Bool:
    var A = List[BFloat16](length=m * k, fill=0)
    var B = List[BFloat16](length=k * n, fill=0)
    var iRC = 2
    var iCC = 2 * m + 3
    var C = List[BFloat16](length=n * iCC, fill=0)
    for i in range(m * k):
        A[i] = BFloat16(random_float64(-1, 1))
    for i in range(k * n):
        B[i] = BFloat16(random_float64(-1, 1))
    for i in range(len(C)):
        C[i] = BFloat16(random_float64(-1, 1))
    var C0 = C.copy()
    var Ap = A.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var Bp = B.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var Cp = C.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    gemm_bf16(m, n, k, alpha, Ap, k, 1, Bp, n, 1, beta, Cp, iRC, iCC, ws)
    for i in range(m):
        for j in range(n):
            var s = 0.0
            var sa = 0.0
            for l in range(k):
                var p = Float64(A[i * k + l]) * Float64(B[l * n + j])
                s += p
                sa += abs(p)
            var c0 = Float64(C0[i * iRC + j * iCC])
            var expect = Float64(alpha) * s + Float64(beta) * c0
            var bound = Float64(abs(alpha)) * sa + Float64(abs(beta)) * abs(c0)
            if abs(Float64(C[i * iRC + j * iCC]) - expect) > (
                2.0 ** -7 * abs(expect) + 1e-5 * bound + 1e-30
            ):
                print("  WRONG strided m n k", m, n, k, "at", i, j)
                return False
    # the elements between those of C are untouched
    for e in range(len(C)):
        var i = (e % iCC) // iRC
        if (e % iCC) % iRC != 0 or i >= m:
            if C[e] != C0[e]:
                print("  WRONG strided: element", e, "outside C changed")
                return False
    return True


def main():
    seed(3)
    var ws = Workspace()
    var tests = 0
    var failed = 0
    var sizes = [1, 7, 31, 32, 33, 64, 65, 100]
    var ks = [1, 2, 3, 31, 32, 33, 100]
    for m in sizes:
        for n in sizes:
            for k in ks:
                for cs in range(4):
                    var alpha = Float32(1.0) if cs < 2 else Float32(2.0)
                    var beta = Float32(cs % 2) if cs < 3 else Float32(0.5)
                    var ok = check(m, n, k, alpha, beta, (m + k) % 2 == 0,
                                   (n + k) % 3 == 0, cs % 2 == 0, ws)
                    tests += 1
                    if not ok:
                        failed += 1
    # all eight combinations of storage orders at one size
    for o in range(8):
        tests += 1
        if not check(96, 80, 70, 1.0, 1.0, o & 1 != 0, o & 2 != 0,
                     o & 4 != 0, ws):
            failed += 1
    # k larger than KC = 2048: blocks of k, the sums in the float32 buffer
    # of the workspace; all four modes, odd k in the last block
    for kk in [2048, 2049, 4096, 4101]:
        for cs in range(4):
            var alpha = Float32(1.0) if cs < 2 else Float32(2.0)
            var beta = Float32(cs % 2) if cs < 3 else Float32(0.5)
            tests += 1
            if not check(40, 33, kk, alpha, beta, cs % 2 == 0, cs < 2,
                         cs != 1, ws):
                failed += 1
    # several blocks of A (MC = 512) and of B (NC = 1024) with blocks of k
    tests += 2
    if not check(600, 40, 4101, 2.0, 0.5, False, False, False, ws):
        failed += 1
    if not check(40, 1100, 2100, 1.0, 1.0, True, False, False, ws):
        failed += 1
    for cs in range(3):
        var beta = Float32(0.0) if cs == 0 else (
            Float32(1.0) if cs == 1 else Float32(0.5))
        tests += 1
        if not check_strided(70, 45, 4101, Float32(1 + cs), beta, ws):
            failed += 1
    for m in [1, 31, 33, 70]:
        for n in [1, 32, 45]:
            for cs in range(3):
                var beta = Float32(0.0) if cs == 0 else (
                    Float32(1.0) if cs == 1 else Float32(0.5))
                tests += 1
                if not check_strided(m, n, 37, Float32(1 + cs), beta, ws):
                    failed += 1
    print("tests:", tests, " failed:", failed)
