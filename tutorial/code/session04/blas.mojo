# A tiny BLAS for vectors and matrices with strides:
#   element i of a vector x is x[unsafe_offset=i * incX],
#   element (i, j) of a matrix A is A[unsafe_offset=i * incRow + j * incCol].

# double *x and const double *x
comptime PtrFloat64 = MutPointer[Float64, MutUntrackedOrigin]
comptime ImmPtrFloat64 = ImmPointer[Float64, ImmUntrackedOrigin]


# the pointer to the elements of a list
def ptr(mut x: List[Float64]) -> PtrFloat64:
    return x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


# x, right-aligned in a field of the given width.  Numbers are ASCII, so
# the number of bytes is the number of characters.
def pad(x: Float64, width: Int) -> String:
    var s = String(x)
    while s.byte_length() < width:
        s = " " + s
    return s


def print_vector(n: Int, x: ImmPtrFloat64, incX: Int):
    for i in range(n):
        print(pad(x[unsafe_offset=i * incX], 6), end="")
    print()


# x <- alpha x.  For alpha = 0, x is overwritten with zeros and not read:
# it may contain NaN (not a number) or not be initialized at all, and
# 0 * NaN would be NaN.
def scal(n: Int, alpha: Float64, x: PtrFloat64, incX: Int):
    if alpha != 0:
        for i in range(n):
            x[unsafe_offset=i * incX] *= alpha
    else:
        for i in range(n):
            x[unsafe_offset=i * incX] = 0


# y <- y + alpha x
def axpy(
    n: Int,
    alpha: Float64,
    x: ImmPtrFloat64,
    incX: Int,
    y: PtrFloat64,
    incY: Int,
):
    for i in range(n):
        y[unsafe_offset=i * incY] += alpha * x[unsafe_offset=i * incX]


# x^T y
def dot(
    n: Int, x: ImmPtrFloat64, incX: Int, y: ImmPtrFloat64, incY: Int
) -> Float64:
    var s = 0.0
    for i in range(n):
        s += x[unsafe_offset=i * incX] * y[unsafe_offset=i * incY]
    return s


# A(i, j) = i * n + j + 1, so the elements are numbered row by row
def init_matrix(m: Int, n: Int, A: PtrFloat64, incRow: Int, incCol: Int):
    for j in range(n):
        for i in range(m):
            A[unsafe_offset=i * incRow + j * incCol] = Float64(i * n + j + 1)


def print_matrix(m: Int, n: Int, A: ImmPtrFloat64, incRow: Int, incCol: Int):
    for i in range(m):
        for j in range(n):
            print(pad(A[unsafe_offset=i * incRow + j * incCol], 6), end="")
        print()


# How the functions are used.  A program that imports the module has its
# own main; this one is only run by "mojo run blas.mojo".
def main():
    var A_memory: List[Float64] = [1, 2, 3, 4, 5, 6]
    var numRowsA = 2
    var numColsA = 3
    var A = ptr(A_memory)
    var incRowA = numColsA  # row major
    var incColA = 1

    print_matrix(numRowsA, numColsA, A, incRowA, incColA)

    # the last column times 1.5
    scal(numRowsA, 1.5, A.unsafe_offset(2 * incColA), incRowA)
    print()
    print_matrix(numRowsA, numColsA, A, incRowA, incColA)

    # row 0 times row 1
    print()
    print(dot(numColsA, A, incColA, A.unsafe_offset(incRowA), incColA))

    # row 1 <- row 1 + 1.5 row 0
    axpy(numColsA, 1.5, A, incColA, A.unsafe_offset(incRowA), incColA)
    print()
    print_matrix(numRowsA, numColsA, A, incRowA, incColA)

    _ = A_memory^  # important: A_memory must live until here (see I.4.5)
