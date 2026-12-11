# GEMM (general matrix-matrix multiply) for bfloat16 on one core with the
# matrix unit of SME2 (Arm Scalable Matrix Extension 2):
#
#   C <- beta C + alpha A B,   A, B and C in bfloat16, alpha and beta float32
#
# The products are summed in float32, in the ZA array and between blocks
# of k in a float32 buffer; C is rounded to bfloat16 once.  The algorithm,
# every function and every instruction are described in
# doc/bf16-gemm/bf16-gemm.pdf.  The order of this file is the order of the
# document: from the bottom of the call tree to the top.
#
#   for jc (NC columns of C and B):
#     for ic (MC rows of C and A):
#       for pc (KC values of k):        pack B(pc:pc+kc, jc:jc+nc)
#                                       pack A(ic:ic+mc, pc:pc+kc)
#         mgemm (streaming mode):       all 32 x 32 tiles of the block
#           ukernel:                    one tile, the k loop in assembly
#
# The workspace has a fixed size, independent of m, n and k.  For k <= KC
# the block of B is packed once per jc, otherwise once per ic and pc.  k
# is split into blocks of equal size, at most KC.

from std.math import ceildiv
from std.memory import bitcast
from std.sys._assembly import inlined_assembly

comptime bf16 = DType.bfloat16
comptime PtrB = MutPointer[BFloat16, MutUntrackedOrigin]
comptime PtrF = MutPointer[Float32, MutUntrackedOrigin]

comptime MR = 32  # rows of a tile of C, rows of a panel of A
comptime NR = 32  # columns of a tile of C, columns of a panel of B
comptime MC = 512  # rows of a block of A and C
comptime NC = 1024  # columns of a block of B and C
comptime KC = 2048  # values of k in a block of A and B (even)


# ---------------------------------------------------------------------------
# Assembly helpers
# ---------------------------------------------------------------------------

# Everything an assembly block below may change besides its operands: the
# scratch registers x9 .. x17, memory, the condition flags, all vector and
# predicate registers, and ZA.  ~{za} tells the compiler that the block uses
# ZA: a function with llvm.arm_new_za then gets the ZA setup (the lazy save
# of a caller's ZA content, smstart za, smstop za); without it the first ZA
# instruction raises SIGILL (illegal-instruction signal).
comptime CLOBBERS = (
    "~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17}"
    ",~{memory},~{cc}"
    ",~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7}"
    ",~{v8},~{v9},~{v10},~{v11},~{v12},~{v13},~{v14},~{v15}"
    ",~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23}"
    ",~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31}"
    ",~{p0},~{p1},~{p2},~{p3},~{p4},~{p5},~{p6},~{p7}"
    ",~{p8},~{p9},~{p10},~{p11},~{p12},~{p13},~{p14},~{p15}"
    ",~{ffr},~{fpmr},~{za}"
)


# FPSR (floating-point status register): entering and leaving streaming
# mode sets all its cumulative exception flags.  gemm_bf16 saves it before
# and restores it after the streaming code.
@always_inline
def fpsr_get() -> UInt64:
    return inlined_assembly["mrs $0, fpsr", UInt64, constraints="=r"]()


@always_inline
def fpsr_set(value: UInt64):
    inlined_assembly["msr fpsr, $0", NoneType, constraints="r,~{memory}"](
        value
    )


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------

# A panel holds per pair of k values (l, l+1) its 32 rows (A) or columns
# (B) as 32 pairs [x(r, l), x(r, l+1)], r = 0 .. 31: 64 bfloat16 values,
# 128 bytes, two vectors.  An odd last k is padded with zero, so are the
# rows r >= rows.
#
# The fast path: the 32 rows of X with the pairs of k contiguous (32-bit
# words), transposed through ZA.  Per 16 pairs, word c of row r of X goes
# into horizontal slice r of ZA0.S (r < 16) or ZA1.S (r >= 16); vertical
# slice c of ZA0.S and ZA1.S is then pair c of the 32 rows: two vectors of
# the panel.
# Operands: $0 kp pairs (>= 1), $1 X, $2 row stride of X in bytes, $3 P.
comptime PACK_T = """
    ptrue p0.s
    zero {za}
    mov x9, $1                      // x9: pair 0 of the current 16 in row 0
    mov x10, $3                     // x10: write position in P
    mov x11, #0                     // x11: pairs done
1:
    cmp x11, $0
    b.ge 9f
    sub x12, $0, x11                // pairs left
    whilelt p1.s, xzr, x12          // at most 16 of them
    mov x16, #16
    cmp x12, #16
    csel x16, x12, x16, lt          // x16 = min(16, pairs left)
    mov x14, x9                     // row r of X
    add x15, x9, $2, lsl #4         // row r + 16 of X
    mov w13, #0
2:
    ld1w {za0h.s[w13, 0]}, p1/z, [x14]
    ld1w {za1h.s[w13, 0]}, p1/z, [x15]
    add x14, x14, $2
    add x15, x15, $2
    add w13, w13, #1
    cmp w13, #16
    b.lt 2b
    mov w13, #0
3:
    add x17, x10, #64
    st1w {za0v.s[w13, 0]}, p0, [x10]  // pair w13 of rows 0 .. 15
    st1w {za1v.s[w13, 0]}, p0, [x17]  // pair w13 of rows 16 .. 31
    add x10, x10, #128
    add w13, w13, #1
    cmp x13, x16
    b.lt 3b
    add x9, x9, #64                 // the next 16 pairs
    add x11, x11, #16
    b 1b
9:
"""


# A streaming function with its own ZA: the call switches the mode, the
# compiler switches ZA on and off in it.
@__llvm_metadata(`llvm.arm_streaming`, `llvm.arm_new_za`)
@no_inline
def pack_transpose(kp: Int, X: PtrB, incR: Int, P: PtrB):
    inlined_assembly[PACK_T, NoneType, constraints="r,r,r,r," + CLOBBERS](
        kp, X, incR * 2, P
    )


# One panel of a matrix X: element (r, l) (r = 0 .. rows-1 a row of A or a
# column of B, l = 0 .. kc-1 the index of k) is X[r*incR + l*incL].
def pack_panel(rows: Int, kc: Int, X: PtrB, incR: Int, incL: Int, P: PtrB):
    var kp = ceildiv(kc, 2)
    if rows == 32 and incL == 1 and kc % 2 == 0 and incR % 2 == 0 and (
        Int(X) % 4 == 0
    ):
        # the pairs are 32-bit words: transposed through ZA
        pack_transpose(kp, X, incR, P)
        return
    if rows == 32 and incR == 1:
        # the 32 values of a k are contiguous: interleave two of them
        for l2 in range(kp):
            var l = 2 * l2
            var a = X.unsafe_load[width=32](l * incL)
            var b = SIMD[bf16, 32](0)
            if l + 1 < kc:
                b = X.unsafe_load[width=32]((l + 1) * incL)
            P.unsafe_store(l2 * 64, a.interleave(b))
        return
    # the general case, element by element
    for l2 in range(kp):
        var l = 2 * l2
        var Q = P.unsafe_offset(l2 * 64)
        for r in range(32):
            var x0 = BFloat16(0)
            var x1 = BFloat16(0)
            if r < rows:
                x0 = X[unsafe_offset=r * incR + l * incL]
                if l + 1 < kc:
                    x1 = X[unsafe_offset=r * incR + (l + 1) * incL]
            Q[unsafe_offset=2 * r] = x0
            Q[unsafe_offset=2 * r + 1] = x1


# The mc x kc block of A in panels of MR rows, one after the other.
def pack_A(mc: Int, kc: Int, A: PtrB, incRowA: Int, incColA: Int, Ap: PtrB):
    var kp = ceildiv(kc, 2)
    var i = 0
    while i < mc:
        pack_panel(min(MR, mc - i), kc, A.unsafe_offset(i * incRowA),
                   incRowA, incColA, Ap.unsafe_offset(i * 2 * kp))
        i += MR


# The kc x nc block of B in panels of NR columns, one after the other.
def pack_B(kc: Int, nc: Int, B: PtrB, incRowB: Int, incColB: Int, Bp: PtrB):
    var kp = ceildiv(kc, 2)
    var j = 0
    while j < nc:
        pack_panel(min(NR, nc - j), kc, B.unsafe_offset(j * incColB),
                   incColB, incRowB, Bp.unsafe_offset(j * 2 * kp))
        j += NR


# ---------------------------------------------------------------------------
# Micro kernel
# ---------------------------------------------------------------------------

# One tile of C, rows 0 .. mr-1 and columns 0 .. nr-1 (mr, nr <= 32), C
# with unit row stride.  ZA0.S .. ZA3.S hold the tile: ZA(t) the rows
# 16 (t % 2) .. +15 of the columns 16 (t / 2) .. +15, transposed (a
# horizontal slice is a piece of a column of C).  A column of the tile is
# 32 bfloat16 values, one vector: the predicate p2 (16-bit elements, the
# first mr active) covers the rows, the loops over the slices stop at nr.
# Mode: 0  alpha = 1, beta = 0: ZA stored as it is
#       1  alpha = 1, beta = 1: C loaded into ZA first, stored as it is
#       2  beta = 0:            the slices multiplied by alpha, C not read
#       3  otherwise:           alpha times the slices plus beta C
# Blocks of k: bit 0 of $10 marks the first block (ZA from zero, or from C
# in mode 1), bit 1 the last (ZA to C with the mode).  Otherwise ZA comes
# from and goes to W, the float32 sums of the tile: the 64 vectors of the
# ZA array one after the other (4096 bytes, see update_strided).
# Operands: $0 kp pairs of k (>= 1), $1 A panel, $2 B panel, $3 C, $4 ldC
# in bytes, $5 mr, $6 nr, $7 alpha, $8 beta (the bits of the float32
# values), $9 mode, $10 first and last block, $11 W.
comptime KERNEL = """
    ptrue p0.s                      // all 16 lanes of 32 bits
    ptrue p1.h                      // all 32 lanes of 16 bits
    ptrue pn8.h                     // the same as a counter, for 2 vectors
    whilelt p2.h, xzr, $5           // the rows of C: lanes 0 .. mr-1
    mov x16, $7
    dup z30.s, w16                  // z30: alpha in every lane
    mov x16, $8
    dup z29.s, w16                  // z29: beta in every lane
    mov z31.h, #0                   // z31: zero, for widening
    mov x15, #16
    cmp $6, x15
    csel x15, $6, x15, lt           // x15: columns in ZA0/ZA1, min(nr, 16)
    sub x17, $6, x15                // x17: columns in ZA2/ZA3, nr - x15
    tbz $10, #0, 15f                // not the first block: ZA from W
    zero {za}
    cmp $9, #1
    b.ne 20f
    mov w12, #0                     // mode 1: load C into ZA
    mov x13, $3                     // column 0 of C
11:
    cmp x12, x15
    b.ge 12f
    ld1h {z8.h}, p2/z, [x13]        // 32 values of the column
    zip1 z4.h, z31.h, z8.h          // rows 0 .. 15 as float32
    zip2 z5.h, z31.h, z8.h          // rows 16 .. 31 as float32
    mova za0h.s[w12, 0], p0/m, z4.s
    mova za1h.s[w12, 0], p0/m, z5.s
    add x13, x13, $4                // next column
    add w12, w12, #1
    b 11b
12:
    mov w12, #0
    add x13, $3, $4, lsl #4         // column 16 of C
13:
    cmp x12, x17
    b.ge 20f
    ld1h {z8.h}, p2/z, [x13]
    zip1 z4.h, z31.h, z8.h
    zip2 z5.h, z31.h, z8.h
    mova za2h.s[w12, 0], p0/m, z4.s
    mova za3h.s[w12, 0], p0/m, z5.s
    add x13, x13, $4
    add w12, w12, #1
    b 13b
15:
    mov w12, #0                     // ZA from W, vector by vector
    mov x13, $11
16:
    ldr za[w12, 0], [x13]           // vector w12 of the ZA array
    add x13, x13, #64
    add w12, w12, #1
    cmp w12, #64
    b.lt 16b
20:
    mov x9, $1                      // x9: A panel
    mov x10, $2                     // x10: B panel
    mov x11, $0                     // x11: pairs of k left
21:
    ld1h {z0.h-z1.h}, pn8/z, [x9]   // 32 rows of A, one pair of k
    ld1h {z2.h-z3.h}, pn8/z, [x10]  // 32 columns of B, the same pair
    bfmopa za0.s, p1/m, p1/m, z2.h, z0.h
    bfmopa za1.s, p1/m, p1/m, z2.h, z1.h
    bfmopa za2.s, p1/m, p1/m, z3.h, z0.h
    bfmopa za3.s, p1/m, p1/m, z3.h, z1.h
    add x9, x9, #128
    add x10, x10, #128
    subs x11, x11, #1
    b.ne 21b
    tbnz $10, #1, 30f               // the last block: ZA to C
    mov w12, #0                     // otherwise ZA to W
    mov x13, $11
25:
    str za[w12, 0], [x13]
    add x13, x13, #64
    add w12, w12, #1
    cmp w12, #64
    b.lt 25b
    b 39f
30:
    mov w12, #0                     // store ZA0/ZA1 to columns 0 .. 15
    mov x13, $3
31:
    cmp x12, x15
    b.ge 32f
    mova z4.s, p0/m, za0h.s[w12, 0] // rows 0 .. 15 of the column
    mova z5.s, p0/m, za1h.s[w12, 0] // rows 16 .. 31
    cmp $9, #2
    b.lt 34f
    fmul z4.s, z4.s, z30.s          // modes 2, 3: times alpha
    fmul z5.s, z5.s, z30.s
    cmp $9, #3
    b.lt 34f
    ld1h {z8.h}, p2/z, [x13]        // mode 3: plus beta C
    zip1 z6.h, z31.h, z8.h
    zip2 z7.h, z31.h, z8.h
    fmla z4.s, p0/m, z6.s, z29.s
    fmla z5.s, p0/m, z7.s, z29.s
34:
    bfcvt z8.h, {z4.s-z5.s}         // 32 float32 to 32 bfloat16
    st1h {z8.h}, p2, [x13]          // the rows 0 .. mr-1 of the column
    add x13, x13, $4
    add w12, w12, #1
    b 31b
32:
    mov w12, #0                     // store ZA2/ZA3 to columns 16 .. 31
    add x13, $3, $4, lsl #4
33:
    cmp x12, x17
    b.ge 39f
    mova z4.s, p0/m, za2h.s[w12, 0]
    mova z5.s, p0/m, za3h.s[w12, 0]
    cmp $9, #2
    b.lt 35f
    fmul z4.s, z4.s, z30.s
    fmul z5.s, z5.s, z30.s
    cmp $9, #3
    b.lt 35f
    ld1h {z8.h}, p2/z, [x13]
    zip1 z6.h, z31.h, z8.h
    zip2 z7.h, z31.h, z8.h
    fmla z4.s, p0/m, z6.s, z29.s
    fmla z5.s, p0/m, z7.s, z29.s
35:
    bfcvt z8.h, {z4.s-z5.s}
    st1h {z8.h}, p2, [x13]
    add x13, x13, $4
    add w12, w12, #1
    b 33b
39:
"""


@always_inline
def ukernel(kp: Int, A: PtrB, B: PtrB, C: PtrB, ldC: Int, mr: Int, nr: Int,
            alpha: Float32, beta: Float32, mode: Int, blocks: Int, W: PtrF):
    inlined_assembly[
        KERNEL, NoneType, constraints="r,r,r,r,r,r,r,r,r,r,r,r," + CLOBBERS
    ](kp, A, B, C, ldC * 2, mr, nr, Int(bitcast[DType.uint32](alpha)),
      Int(bitcast[DType.uint32](beta)), mode, blocks, W)


# The same product for C with general strides: ZA from zero (first block
# of k) or from W, and always to W.  C is updated from W after the last
# block (update_strided).
# Operands: $0 kp pairs of k, $1 A panel, $2 B panel, $3 W, $4 first and
# last block.
comptime KERNEL_T = """
    ptrue p0.s
    ptrue p1.h
    ptrue pn8.h
    zero {za}
    tbnz $4, #0, 1f                 // the first block: ZA from zero
    mov w12, #0                     // otherwise from W
    mov x13, $3
4:
    ldr za[w12, 0], [x13]
    add x13, x13, #64
    add w12, w12, #1
    cmp w12, #64
    b.lt 4b
1:
    mov x9, $1
    mov x10, $2
    mov x11, $0
2:
    ld1h {z0.h-z1.h}, pn8/z, [x9]
    ld1h {z2.h-z3.h}, pn8/z, [x10]
    bfmopa za0.s, p1/m, p1/m, z2.h, z0.h
    bfmopa za1.s, p1/m, p1/m, z2.h, z1.h
    bfmopa za2.s, p1/m, p1/m, z3.h, z0.h
    bfmopa za3.s, p1/m, p1/m, z3.h, z1.h
    add x9, x9, #128
    add x10, x10, #128
    subs x11, x11, #1
    b.ne 2b
    mov w12, #0                     // ZA to W, vector by vector
    mov x13, $3
3:
    str za[w12, 0], [x13]
    add x13, x13, #64
    add w12, w12, #1
    cmp w12, #64
    b.lt 3b
"""


@always_inline
def ukernel_t(kp: Int, A: PtrB, B: PtrB, W: PtrF, blocks: Int):
    inlined_assembly[KERNEL_T, NoneType, constraints="r,r,r,r,r," + CLOBBERS](
        kp, A, B, W, blocks
    )


# C <- beta C + alpha W for the mr x nr tile, element by element.  Vector
# v = 4 s + t of the ZA array is slice s of ZA(t): column 16 (t / 2) + s,
# rows 16 (t % 2) .. +15.  So W holds column j (rows 0 .. 31) at
# 64 (j % 16) + 32 (j / 16).
@always_inline
def update_strided(mr: Int, nr: Int, alpha: Float32, W: PtrF, beta: Float32,
                   C: PtrB, incRowC: Int, incColC: Int):
    for j in range(nr):
        var w = W.unsafe_offset(64 * (j % 16) + 32 * (j // 16))
        for i in range(mr):
            var cij = C.unsafe_offset(i * incRowC + j * incColC)
            var v = alpha * w[unsafe_offset=i]
            if beta != 0.0:
                v += beta * cij[].cast[DType.float32]()
            cij[] = v.cast[bf16]()


# ---------------------------------------------------------------------------
# Macro kernel
# ---------------------------------------------------------------------------


# The mode of KERNEL for alpha and beta (NaN is neither 0 nor 1: mode 3).
@always_inline
def kernel_mode(alpha: Float32, beta: Float32) -> Int:
    if alpha == 1.0 and beta == 0.0:
        return 0
    if alpha == 1.0 and beta == 1.0:
        return 1
    if beta == 0.0:
        return 2
    return 3


# All tiles of the mc x nc block of C from the packed blocks Ap and Bp
# (kp pairs of k, one block of k).  blocks: bit 0 the first block of k,
# bit 1 the last.  The sums of the tiles between blocks of k are in Wp:
# the tile (i, j) at (i / MR + (j / NR) MC / MR) MR NR.  A streaming
# function with its own ZA: the call switches the mode, the compiler
# switches ZA on and off in it.
@__llvm_metadata(`llvm.arm_streaming`, `llvm.arm_new_za`)
@no_inline
def mgemm(mc: Int, nc: Int, kp: Int, alpha: Float32, Ap: PtrB, Bp: PtrB,
          beta: Float32, C: PtrB, incRowC: Int, incColC: Int, blocks: Int,
          Wp: PtrF):
    var mode = kernel_mode(alpha, beta)
    var j = 0
    while j < nc:
        var nr = min(NR, nc - j)
        var i = 0
        while i < mc:
            var mr = min(MR, mc - i)
            var A = Ap.unsafe_offset(i * 2 * kp)
            var B = Bp.unsafe_offset(j * 2 * kp)
            var Cij = C.unsafe_offset(i * incRowC + j * incColC)
            var W = Wp.unsafe_offset((i // MR + (j // NR) * (MC // MR))
                                     * MR * NR)
            if incRowC == 1:
                ukernel(kp, A, B, Cij, incColC, mr, nr, alpha, beta, mode,
                        blocks, W)
            else:
                ukernel_t(kp, A, B, W, blocks)
                if blocks & 2 != 0:
                    update_strided(mr, nr, alpha, W, beta, Cij, incRowC,
                                   incColC)
            i += MR
        j += NR


# ---------------------------------------------------------------------------
# Frame
# ---------------------------------------------------------------------------


# The buffers for the packed blocks of A and B and the float32 sums of a
# block of C, allocated once with a fixed size (8 MiB (mebibytes)),
# independent of the matrices: no call of gemm_bf16 allocates memory.
struct Workspace(Movable):
    var A: List[BFloat16]
    var B: List[BFloat16]
    var C: List[Float32]

    def __init__(out self):
        self.A = List[BFloat16](length=MC * KC, fill=0)
        self.B = List[BFloat16](length=KC * NC, fill=0)
        self.C = List[Float32](length=MC * NC, fill=0)

    def ptr_A(mut self) -> PtrB:
        return self.A.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def ptr_B(mut self) -> PtrB:
        return self.B.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def ptr_C(mut self) -> PtrF:
        return self.C.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


# C <- beta C (for beta = 0 without reading C, which may contain NaN).
def gescal(m: Int, n: Int, beta: Float32, C: PtrB, incRowC: Int,
           incColC: Int):
    if beta == 1.0:
        return
    for j in range(n):
        for i in range(m):
            var cij = C.unsafe_offset(i * incRowC + j * incColC)
            if beta == 0.0:
                cij[] = BFloat16(0)
            else:
                cij[] = (beta * cij[].cast[DType.float32]()).cast[bf16]()


# C <- beta C + alpha A B with A m x k, B k x n, C m x n; element (i, j)
# of C is C[i*incRowC + j*incColC], likewise for A and B.
def gemm_bf16(
    m: Int, n: Int, k: Int, alpha: Float32,
    A: PtrB, incRowA: Int, incColA: Int,
    B: PtrB, incRowB: Int, incColB: Int,
    beta: Float32, C: PtrB, incRowC: Int, incColC: Int,
    mut ws: Workspace,
):
    # The micro kernel needs unit row stride of C for its fast path: for
    # C closer to row major compute C^T = B^T A^T instead.
    if abs(incRowC) > abs(incColC):
        gemm_bf16(n, m, k, alpha, B, incColB, incRowB, A, incColA, incRowA,
                  beta, C, incColC, incRowC, ws)
        return
    if m <= 0 or n <= 0:
        return
    if alpha == 0.0 or k <= 0:
        gescal(m, n, beta, C, incRowC, incColC)
        return

    var Ap = ws.ptr_A()
    var Bp = ws.ptr_B()
    var Wp = ws.ptr_C()
    # k in nk blocks of equal size kb (even, at most KC), the last one
    # possibly smaller: no short last block of k.
    var nk = ceildiv(k, KC)
    var kb = ceildiv(ceildiv(k, nk), 2) * 2

    var fpsr = fpsr_get()
    var jc = 0
    while jc < n:
        var nc = min(NC, n - jc)
        if k <= KC:
            # one block of k: B packed once for all blocks of A
            pack_B(k, nc, B.unsafe_offset(jc * incColB), incRowB, incColB,
                   Bp)
        var ic = 0
        while ic < m:
            var mc = min(MC, m - ic)
            var Cb = C.unsafe_offset(ic * incRowC + jc * incColC)
            var pc = 0
            while pc < k:
                var kc = min(kb, k - pc)
                if k > KC:
                    var Bb = B.unsafe_offset(pc * incRowB + jc * incColB)
                    pack_B(kc, nc, Bb, incRowB, incColB, Bp)
                pack_A(mc, kc, A.unsafe_offset(ic * incRowA + pc * incColA),
                       incRowA, incColA, Ap)
                var blocks = (1 if pc == 0 else 0) + (2 if pc + kc == k else 0)
                mgemm(mc, nc, ceildiv(kc, 2), alpha, Ap, Bp, beta, Cb,
                      incRowC, incColC, blocks, Wp)
                pc += kb
            ic += MC
        jc += NC
    fpsr_set(fpsr)
