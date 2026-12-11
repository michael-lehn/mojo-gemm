# Peak throughput of the SME (Scalable Matrix Extension) outer-product
# instructions on one core, for each data type the M5 supports:
#
#   fmopa  za.s, z.s       float32 x float32 -> float32
#   fmopa  za.d, z.d       float64 x float64 -> float64
#   bfmopa za.s, z.h       bfloat16 pairs    -> float32  (widening)
#   fmopa  za.s, z.h       float16 pairs     -> float32  (widening)
#   fmopa  za.h, z.h       float16           -> float16
#   smopa  za.s, z.b       int8 quadruples   -> int32    (widening)
#
# Each loop iteration issues 8 independent outer products (into different
# ZA tiles, from different Z registers), so the result is the issue
# throughput, not the latency.  No memory is touched: this is the ceiling
# a GEMM (general matrix-matrix multiply) kernel can approach, not what
# one reaches.  Operations per instruction for a streaming vector length
# of 512 bits: fmopa .s 16 x 16 multiply-adds, .d 8 x 8, the widening ones
# 16 x 16 x 2 (half precision) or 16 x 16 x 4 (int8), .h 32 x 32; one
# multiply-add counts as 2 operations.
#
#   ./bench-sme-peak [iterations]      (default 20000000)

from std.sys import argv
from std.sys._assembly import inlined_assembly
from std.time import perf_counter_ns

from ugemm_sme import CLOBBERS


comptime F32 = """
    smstart
    ptrue p0.b
    zero {za}
    mov x9, $0
1:
    fmopa za0.s, p0/m, p0/m, z0.s, z8.s
    fmopa za1.s, p0/m, p0/m, z1.s, z9.s
    fmopa za2.s, p0/m, p0/m, z2.s, z10.s
    fmopa za3.s, p0/m, p0/m, z3.s, z11.s
    fmopa za0.s, p0/m, p0/m, z4.s, z12.s
    fmopa za1.s, p0/m, p0/m, z5.s, z13.s
    fmopa za2.s, p0/m, p0/m, z6.s, z14.s
    fmopa za3.s, p0/m, p0/m, z7.s, z15.s
    subs x9, x9, #1
    b.ne 1b
    smstop
"""

comptime F64 = """
    smstart
    ptrue p0.b
    zero {za}
    mov x9, $0
1:
    fmopa za0.d, p0/m, p0/m, z0.d, z8.d
    fmopa za1.d, p0/m, p0/m, z1.d, z9.d
    fmopa za2.d, p0/m, p0/m, z2.d, z10.d
    fmopa za3.d, p0/m, p0/m, z3.d, z11.d
    fmopa za4.d, p0/m, p0/m, z4.d, z12.d
    fmopa za5.d, p0/m, p0/m, z5.d, z13.d
    fmopa za6.d, p0/m, p0/m, z6.d, z14.d
    fmopa za7.d, p0/m, p0/m, z7.d, z15.d
    subs x9, x9, #1
    b.ne 1b
    smstop
"""

comptime BF16 = """
    smstart
    ptrue p0.b
    zero {za}
    mov x9, $0
1:
    bfmopa za0.s, p0/m, p0/m, z0.h, z8.h
    bfmopa za1.s, p0/m, p0/m, z1.h, z9.h
    bfmopa za2.s, p0/m, p0/m, z2.h, z10.h
    bfmopa za3.s, p0/m, p0/m, z3.h, z11.h
    bfmopa za0.s, p0/m, p0/m, z4.h, z12.h
    bfmopa za1.s, p0/m, p0/m, z5.h, z13.h
    bfmopa za2.s, p0/m, p0/m, z6.h, z14.h
    bfmopa za3.s, p0/m, p0/m, z7.h, z15.h
    subs x9, x9, #1
    b.ne 1b
    smstop
"""

comptime F16W = """
    smstart
    ptrue p0.b
    zero {za}
    mov x9, $0
1:
    fmopa za0.s, p0/m, p0/m, z0.h, z8.h
    fmopa za1.s, p0/m, p0/m, z1.h, z9.h
    fmopa za2.s, p0/m, p0/m, z2.h, z10.h
    fmopa za3.s, p0/m, p0/m, z3.h, z11.h
    fmopa za0.s, p0/m, p0/m, z4.h, z12.h
    fmopa za1.s, p0/m, p0/m, z5.h, z13.h
    fmopa za2.s, p0/m, p0/m, z6.h, z14.h
    fmopa za3.s, p0/m, p0/m, z7.h, z15.h
    subs x9, x9, #1
    b.ne 1b
    smstop
"""

comptime F16 = """
    smstart
    ptrue p0.b
    zero {za}
    mov x9, $0
1:
    fmopa za0.h, p0/m, p0/m, z0.h, z8.h
    fmopa za1.h, p0/m, p0/m, z1.h, z9.h
    fmopa za0.h, p0/m, p0/m, z2.h, z10.h
    fmopa za1.h, p0/m, p0/m, z3.h, z11.h
    fmopa za0.h, p0/m, p0/m, z4.h, z12.h
    fmopa za1.h, p0/m, p0/m, z5.h, z13.h
    fmopa za0.h, p0/m, p0/m, z6.h, z14.h
    fmopa za1.h, p0/m, p0/m, z7.h, z15.h
    subs x9, x9, #1
    b.ne 1b
    smstop
"""

comptime I8 = """
    smstart
    ptrue p0.b
    zero {za}
    mov x9, $0
1:
    smopa za0.s, p0/m, p0/m, z0.b, z8.b
    smopa za1.s, p0/m, p0/m, z1.b, z9.b
    smopa za2.s, p0/m, p0/m, z2.b, z10.b
    smopa za3.s, p0/m, p0/m, z3.b, z11.b
    smopa za0.s, p0/m, p0/m, z4.b, z12.b
    smopa za1.s, p0/m, p0/m, z5.b, z13.b
    smopa za2.s, p0/m, p0/m, z6.b, z14.b
    smopa za3.s, p0/m, p0/m, z7.b, z15.b
    subs x9, x9, #1
    b.ne 1b
    smstop
"""


# Latency checks: all 8 outer products into one tile (a dependency chain),
# and the widening bfmopa with one outer product per tile per iteration.
comptime F32_CHAIN = """
    smstart
    ptrue p0.b
    zero {za}
    mov x9, $0
1:
    fmopa za0.s, p0/m, p0/m, z0.s, z8.s
    fmopa za0.s, p0/m, p0/m, z1.s, z9.s
    fmopa za0.s, p0/m, p0/m, z2.s, z10.s
    fmopa za0.s, p0/m, p0/m, z3.s, z11.s
    fmopa za0.s, p0/m, p0/m, z4.s, z12.s
    fmopa za0.s, p0/m, p0/m, z5.s, z13.s
    fmopa za0.s, p0/m, p0/m, z6.s, z14.s
    fmopa za0.s, p0/m, p0/m, z7.s, z15.s
    subs x9, x9, #1
    b.ne 1b
    smstop
"""

comptime BF16_CHAIN = """
    smstart
    ptrue p0.b
    zero {za}
    mov x9, $0
1:
    bfmopa za0.s, p0/m, p0/m, z0.h, z8.h
    bfmopa za0.s, p0/m, p0/m, z1.h, z9.h
    bfmopa za0.s, p0/m, p0/m, z2.h, z10.h
    bfmopa za0.s, p0/m, p0/m, z3.h, z11.h
    bfmopa za0.s, p0/m, p0/m, z4.h, z12.h
    bfmopa za0.s, p0/m, p0/m, z5.h, z13.h
    bfmopa za0.s, p0/m, p0/m, z6.h, z14.h
    bfmopa za0.s, p0/m, p0/m, z7.h, z15.h
    subs x9, x9, #1
    b.ne 1b
    smstop
"""


@no_inline
def run[ASM: StaticString](iters: Int) -> Float64:
    var t0 = perf_counter_ns()
    inlined_assembly[ASM, NoneType, constraints="r," + CLOBBERS](iters)
    return Float64(perf_counter_ns() - t0) * 1e-9


def report[ASM: StaticString](name: StaticString, ops_per_insn: Int,
                              iters: Int):
    _ = run[ASM](iters // 10)  # warm up
    var best = 1e30
    for _ in range(3):
        best = min(best, run[ASM](iters))
    var insns = Float64(8 * iters)
    print(name, "  ", Float64(Int(insns / best / 1e7)) / 100.0,
          "G instructions/s  ",
          Float64(Int(insns * Float64(ops_per_insn) / best / 1e7)) / 100.0,
          "G operations/s")


def main() raises:
    var args = argv()
    var iters = 20000000
    if len(args) > 1:
        iters = Int(String(args[1]))
    print("# SME outer products, one core, 8 independent per iteration,",
          iters, "iterations")
    report[F32]("fmopa  float32           ", 2 * 16 * 16, iters)
    report[F64]("fmopa  float64           ", 2 * 8 * 8, iters)
    report[BF16]("bfmopa bfloat16->float32 ", 2 * 16 * 16 * 2, iters)
    report[F16W]("fmopa  float16->float32  ", 2 * 16 * 16 * 2, iters)
    report[F16]("fmopa  float16           ", 2 * 32 * 32, iters)
    report[I8]("smopa  int8->int32       ", 2 * 16 * 16 * 4, iters)
    print("# dependency chains: all 8 into one tile")
    report[F32_CHAIN]("fmopa  float32, 1 tile   ", 2 * 16 * 16, iters)
    report[BF16_CHAIN]("bfmopa bfloat16, 1 tile  ", 2 * 16 * 16 * 2, iters)
