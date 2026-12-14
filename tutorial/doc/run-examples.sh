#!/bin/sh
# Runs the examples of the tutorial and writes the console transcripts that
# the document includes (doc/out/*.txt): "$ command", then its output.
# Paths of .mojo files are shortened to file names, the project directory is
# shown as <project>, stack traces are dropped.
#
#   cd tutorial && pixi run sh doc/run-examples.sh

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/doc/out
# the directory of pixi.toml
PROJ=${PIXI_PROJECT_ROOT:-$ROOT}
rm -rf "$OUT"
mkdir -p "$OUT"

# tables of the result types of the arithmetic operators (Chapter 2)
python3 "$ROOT/doc/op-tables.py" || exit 1

# run NAME DIR MAXLINES COMMAND...: transcript of COMMAND, run in code/DIR
run() {
    name=$1 dir=$2 max=$3
    shift 3
    (
        cd "$ROOT/code/$dir" || exit 1
        echo "\$ $*"
        sh -c "$*" 2>&1 |
            sed -E -e 's%(^|[ (])/[^ :]*/([^/ :]+\.mojo)%\1\2%g' -e "s|$ROOT|<project>|g" -e "s|$PROJ|<project>|g" |
            grep -v '^ *#[0-9]* 0x' |
            grep -v 'stack trace was not collected' |
            head -n "$max"
    ) > "$OUT/$name.txt"
}

# session 1: the toolchain
S=session01
run version        $S 10  mojo --version
run commands       $S 20  "mojo --help | sed -n '/^COMMANDS/,/^OPTIONS/p' | sed '\$d'"
run hello-run      $S 10  mojo run hello.mojo
run hello-short    $S 10  mojo hello.mojo
run hello-build    $S 10  "mojo build hello.mojo && ./hello"
run hello-o        $S 10  "mojo build -o greet hello.mojo && ./greet"
run hello-file     $S 10  "file hello && otool -L hello"
run hello-rpath    $S 10  "otool -l hello | grep -A2 LC_RPATH"
run hello-target   $S 10  mojo build --print-effective-target hello.mojo
run hello-nm       $S 30  "nm hello | cut -c1-110"
run hello-ld       $S 10  "mojo build -Xlinker -t hello.mojo | grep -v -e libclang_rt -e /usr/lib/system/"
run hello-object   $S 10  "mojo build --emit object hello.mojo -o hello.o && file hello.o"
run hello-link     $S 10  "clang hello.o -o hello_c -L\$CONDA_PREFIX/lib -lKGENCompilerRTShared -Wl,-rpath,\$CONDA_PREFIX/lib && ./hello_c"
run modules        $S/modules 10 "mojo build main.mojo && ./main"
run module-object  $S/modules 10 "mojo build --emit object scalar.mojo -o scalar.o && nm scalar.o"
run module-nomain  $S/modules 10 mojo build scalar.mojo
run package-noI    $S/package 2  mojo build app/main.mojo
run package-I      $S/package 10 "mojo build -I . app/main.mojo && ./main"
run package-pre    $S/package 10 "mkdir -p prebuilt && mojo precompile mylib -o prebuilt/mylib.mojoc && mojo build -I prebuilt app/main.mojo && ./main"
run axpy1-asm      $S 20  "mojo build --emit asm axpy1.mojo -o axpy1.s && grep -v -E '^[[:space:]]*\\.|^\$|^;' axpy1.s"
run axpy1-asm-off  $S 20  "mojo build --fp-mode contract=off --emit asm axpy1.mojo -o axpy1.s && grep -v -E '^[[:space:]]*\\.|^\$|^;' axpy1.s"
run axpy1-llvm     $S 10  "mojo build --emit llvm axpy1.mojo -o axpy1.ll && grep -A4 '^define' axpy1.ll"
run axpy1-c        $S 20  "mojo build --emit object axpy1.mojo -o axpy1.o && nm axpy1.o && clang use_axpy1.c axpy1.o -o use_axpy1 && ./use_axpy1 && otool -L use_axpy1"
run axpy1-dylib    $S 20  "mojo build --emit shared-lib axpy1.mojo -o libaxpy1.dylib && clang use_axpy1.c -L. -laxpy1 -Wl,-rpath,@executable_path -o use_dylib && ./use_dylib"
( cd "$ROOT/code/$S" && rm -rf hello greet hello.o hello_c axpy1.s axpy1.ll \
    axpy1.o use_axpy1 libaxpy1.dylib use_dylib modules/main modules/scalar.o \
    package/main package/prebuilt )

# session 2: first programs
S=session02
run fn-error    $S 4   mojo run fn_error.mojo
run eps         $S 10  mojo run eps.mojo
run zeta2-usage $S 10  mojo run zeta2.mojo
run zeta2-small $S 20  "mojo run zeta2.mojo 1000 && mojo run zeta2.mojo 1000000"
run zeta2-abc   $S 10  mojo run zeta2.mojo abc
run conv-error  $S 3   mojo build conversion_error.mojo
run zeta2-large $S 20  "mojo build zeta2.mojo && ./zeta2 100000000 && ./zeta2 1000000000"
run zeta2-asm   $S 30  "mojo build --emit asm zeta2_noinline.mojo -o zeta2.s && awk '/^\"_zeta2_noinline::zeta2/,/ret\$/' zeta2.s | grep -v -E '^[[:space:]]*\\.'"
run zeta2-back  $S 20  "mojo build zeta2_backward.mojo && ./zeta2_backward 100000000 && ./zeta2_backward 1000000000"
run pow         $S 10  mojo run pow_accuracy.mojo
run argv-error  $S 12  mojo run argv_error.mojo
run time-res    $S 10  "mojo build time_resolution.mojo && ./time_resolution"
run time-error  $S 8   mojo run time_error.mojo
run literals    $S 20  mojo run literals.mojo
run lit-type    $S 3   mojo run literal_type.mojo
run int-div     $S 10  mojo run int_division.mojo
run lit-range   $S 10  mojo run literal_range.mojo
run strings     $S 20  mojo run strings.mojo
run format-err  $S 12  mojo run format_error.mojo
( cd "$ROOT/code/$S" && rm -f zeta2 zeta2.s zeta2_backward time_resolution )

# session 3: functions, argument conventions and lists
S=session03
run vectors      $S 20  mojo run vectors.mojo
run conventions  $S 20  mojo run conventions.mojo
run mut-error    $S 3   mojo run mut_error.mojo
run read-error   $S 4   mojo run read_error.mojo
run copy-error   $S 12  mojo run copy_error.mojo
run return-error $S 3   mojo run return_error.mojo
run moved-error  $S 3   mojo run moved_error.mojo
run raises-error $S 9   mojo run raises_error.mojo
run bounds-run   $S 2   mojo run bounds.mojo
run bounds-none  $S 10  "mojo build -D ASSERT=none bounds.mojo && ./bounds"
run dot-bench    $S 20  "mojo build dot_bench.mojo && ./dot_bench && mojo build -D ASSERT=none dot_bench.mojo && ./dot_bench"
( cd "$ROOT/code/$S" && rm -f bounds dot_bench )

# session 4: pointers and strides
S=session04
run blas-main        $S 12  mojo run blas.mojo
run ptr-basics       $S 10  mojo run pointers.mojo
run ptr-deprecated   $S 10  mojo run deprecated.mojo
run imm-error        $S 3   mojo run imm_error.mojo
run strided          $S 12  mojo run strided.mojo
run matrix           $S 30  mojo run matrix.mojo
run lifetime-tracked $S 5   mojo run lifetime_tracked.mojo
run lifetime         $S 5   mojo run lifetime.mojo
run dangling         $S 5   mojo run dangling.mojo
run sizes            $S 8   mojo run sizes.mojo
run alloc            $S 5   mojo run alloc.mojo
run alloc-reuse      $S 4   mojo run alloc_reuse.mojo
run alloc-error      $S 3   mojo run alloc_error.mojo

# session 5: structs
S=session05
run vector-demo     $S/step01 10  mojo run vector_demo.mojo
run init-error      $S/step01 3   mojo run init_error.mojo
run gecopy-error    $S/step01 6   mojo run copy_error.mojo
run asm-step01      $S/step01 50  "sh ../asm.sh | tee asm.txt"
run asm-step02      $S/step02 30  "sh ../asm.sh > asm.txt; diff ../step01/asm.txt asm.txt"
run asm-step03      $S/step03 30  "sh ../asm.sh > asm.txt; diff ../step01/asm.txt asm.txt"
run tracer          $S 30  mojo run tracer.mojo
run ownership       $S 40  mojo run ownership.mojo
run transfer-error  $S 3   mojo run transfer_error.mojo
run view-demo       $S/step04 10  mojo run view_demo.mojo
run const-hole      $S/step04 5   mojo run const_hole.mojo
run const-demo      $S/step05 6   mojo run const_demo.mojo
run const-error     $S/step05 24  mojo run const_error.mojo
run offsets-ir      $S 20  "clang -O3 -S -emit-llvm offsets.c -o offsets.ll && grep -E '^  [%r]' offsets.ll"
run chain-asm       $S/step05 60  "mojo run chain.mojo; sh ../asm.sh chain 'blocks_const|block_const|blocks|block_sum|block_dim'"
run free-diff       $S/step06 30  diff ../step05/vector.mojo vector.mojo
run free-demo       $S/step06 3   mojo run free_demo.mojo
run free-error      $S/step06 12  mojo build free_error.mojo -o free_error
( cd "$ROOT/code/$S/step05" && sh ../asm.sh > asm.txt )
run asm-step06      $S/step06 30  "sh ../asm.sh > asm.txt; diff ../step05/asm.txt asm.txt"
run tracked-demo    $S 5   mojo run tracked_demo.mojo
run tracked-alias   $S 6   mojo run tracked_alias.mojo
run tracked-const-demo  $S 3  mojo run tracked_const_demo.mojo
run tracked-const-error $S 6  mojo run tracked_const_error.mojo
run ref-demo        $S 3   mojo run ref_demo.mojo
run ref-imm-error   $S 3   mojo run ref_imm_error.mojo
run origin-error    $S 6   mojo run origin_error.mojo
run ref-alias-error $S 6   mojo run ref_alias_error.mojo
run ref-pointer     $S 3   mojo run ref_pointer.mojo
( cd "$ROOT/code/$S" && rm -f step0[1-6]/asm.txt step0[1-6]/asm_test.s step05/chain.s offsets.ll step06/free_error )

# session 6: compile-time parameters
S=session06
run zeta2-param     $S 5   mojo run zeta2.mojo
run scalar          $S 6   mojo run scalar.mojo
run vector-param    $S 5   mojo run vector_demo.mojo
run self-error      $S 4   mojo run self_error.mojo
run dv-demo         $S/step01 10  mojo run -I .. densevector_demo.mojo
run guard-errors    $S/step01 24  "mojo run -I .. guard_errors.mojo 2>&1 | grep -E \"error:|expected '\""
run trait-demo      $S 5   mojo run trait_demo.mojo
run trait-error     $S 2   "mojo run trait_error.mojo 2>&1 | grep error:"

# session 7: complex numbers
S=session07
run complex-demo    $S 10  mojo run complex_demo.mojo
run complex-error   $S 4   "mojo run complex_error.mojo 2>&1 | grep error:"
run complex-abs     $S 2   "mojo run complex_abs.mojo 2>&1 | grep error:"
run complex-layout  $S 6   mojo run complex_layout.mojo
run complex-norm    $S 3   mojo run complex_norm.mojo

run complex-vector-demo session06/step02 10 mojo run -I .. complex_vector_demo.mojo
run asm-dv-step01   session06/step01 40 "sh ../../session05/asm.sh asm_test 'block|fill|sum|get' | sed -E 's/[(].*/(...)\":/' | tee asm.txt"
run asm-dv-step02   session06/step02 10 "sh ../../session05/asm.sh asm_test 'block|fill|sum|get' | sed -E 's/[(].*/(...)\":/' > asm.txt; diff ../step01/asm.txt asm.txt"
( cd "$ROOT/code/session06" && rm -f step0[12]/asm.txt step0[12]/asm_test.s )

# session 8: BLAS Level 1 on the low level
S=session08
run level1-demo     $S 12  mojo run level1_demo.mojo
run nrm2-demo       $S 8   mojo run nrm2_demo.mojo
run complex-level1-demo $S 14 mojo run complex_level1_demo.mojo
run dot-simd-bench  $S 5   "mojo build dot_bench.mojo -o dot_bench && ./dot_bench"
run dot-simd-asm    $S 90  "sh ../session05/asm.sh dot_bench 'dot1|dot4|dot_simd' | sed -E 's/[(].*/(...)\":/'"
( cd "$ROOT/code/$S" && rm -f dot_bench dot_bench.s )

# session 9: BLAS Level 1 on the high level
S=session09
run writable-error  $S 4   "mojo run writable_error.mojo 2>&1 | grep -E \"error|note: (no|candidate)\""
run blas-demo       $S 8   mojo run -I ../session06 -I ../session06/step02 -I ../session08 blas_demo.mojo
run complex-blas-demo $S 10 mojo run -I ../session06 -I ../session06/step02 -I ../session08 complex_blas_demo.mojo
run conj-test       $S 6   mojo run -I ../session06 -I ../session06/step02 -I ../session08 conj_test.mojo
run assert-default  $S 3   mojo run assert_modes.mojo
run assert-all      $S 2   mojo run -D ASSERT=all assert_modes.mojo
run overload-one   $S/overload 5 mojo run one_module.mojo
run overload-two   $S/overload 1 "mojo run two_modules.mojo 2>&1 | grep error:"
run overload-qual  $S/overload 5 mojo run qualified.mojo
run print-error    $S/overload 2 "mojo run print_error.mojo 2>&1 | grep error:"
run print-std      $S/overload 2 mojo run print_std.mojo

# session 10: the C and the Fortran interface
S=session10
run mblas-build     $S 12  "mojo build --emit object -I ../session08 cblas.mojo -o cblas.o && mojo build --emit object -I ../session08 fblas.mojo -o fblas.o && clang -shared cblas.o fblas.o -o libmblas.dylib && nm -gU libmblas.dylib | head -4 && otool -L libmblas.dylib"
run test-cblas      $S 15  "clang test_cblas.c -L. -lmblas -Wl,-rpath,@executable_path -o test_cblas && ./test_cblas"
run cblas-accel     $S 3   "clang test_cblas.c -framework Accelerate -o test_accel && ./test_cblas > ours.txt && ./test_accel > accel.txt && diff ours.txt accel.txt && echo same output"
run test-fblas      $S 12  "gfortran test_fblas.f90 -L. -lmblas -Wl,-rpath,@executable_path -o test_fblas && ./test_fblas"
run fblas-accel     $S 3   "gfortran test_fblas.f90 -framework Accelerate -o test_faccel && ./test_faccel 2>&1 | grep signal"
run fblas-f2c       $S 3   "gfortran -ff2c test_fblas.f90 -framework Accelerate -o test_faccel && ./test_fblas > ours.txt && ./test_faccel > accel.txt && diff ours.txt accel.txt && echo same output"
run fblas-f2c-ours  $S 3   "gfortran -ff2c test_fblas.f90 -L. -lmblas -Wl,-rpath,@executable_path -o test_fblas && ./test_fblas | grep zdot"
( cd "$ROOT/code/$S" && rm -f cblas.o fblas.o libmblas.dylib test_cblas test_accel test_fblas test_faccel ours.txt accel.txt )

# Appendix A: floating-point numbers, frexp, ldexp, hypot and norm
S=A
run fp-bits         $S 11  mojo run fp_bits.mojo
run frexp-demo      $S 6   mojo run frexp_demo.mojo
run ldexp-bug       $S 7   mojo run ldexp_bug.mojo
run norm-demo       $S 9   mojo run norm_demo.mojo
run norm-bench      $S 3   "mojo build -O3 norm_bench.mojo -o norm_bench && ./norm_bench"
run print-bug       $S 2   mojo run print_bug.mojo
( cd "$ROOT/code/$S" && rm -f norm_bench )

# Part V, chapter 2: a thread of our own
S=V-02
run thread-hello    $S 5   mojo run hello.mojo
run thread-race     $S 3   mojo run race.mojo

# Part V, chapter 3: a lock-free ring for one producer and one consumer
S=V-03
run ring-demo       $S 12  mojo run ring_demo.mojo
run ring-test       $S 5   "mojo build -O3 -I ../V-02 ring_test.mojo -o ring_test && ./ring_test"
run ring-tsan       $S 6   "mojo build -O1 --sanitize thread -I ../V-02 ring_tsan.mojo -o ring_tsan && ./ring_tsan release 2>&1 | grep -E 'WARNING|errors with' ; ./ring_tsan relaxed 2>&1 | grep -E 'WARNING|errors with|SUMMARY' | sed -E 's/ in threads::.*Consumer,P=2.*/ in the consumer (P=RELAXED)/'"
( cd "$ROOT/code/$S" && rm -f ring_test ring_tsan )

# Part V, chapter 4: a ring that drops the oldest value
S=V-04
run drop-demo       $S 5   mojo run drop_demo.mojo
run drop-test       $S 5   "mojo build -O3 -I ../V-02 drop_test.mojo -o drop_test && ./drop_test"
( cd "$ROOT/code/$S" && rm -f drop_test )

# Part V, chapter 5: special-purpose memory pools
S=V-05
run arena-demo      $S 5   mojo run arena_demo.mojo
run arena-test      $S 4   "mojo build -O3 -I ../V-02 arena_test.mojo -o arena_test && ./arena_test"
run arena-bench     $S 4   "mojo build -O3 -I ../V-02 arena_bench.mojo -o arena_bench && ./arena_bench"
run pool-demo       $S 4   mojo run pool_demo.mojo
run pool-test       $S 4   "mojo build -O3 -I ../V-02 pool_test.mojo -o pool_test && ./pool_test"
( cd "$ROOT/code/$S" && rm -f arena_test arena_bench pool_test )
