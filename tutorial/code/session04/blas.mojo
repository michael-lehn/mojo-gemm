# A tiny BLAS for vectors and matrices with strides:
#   element i of a vector x is x[unsafe_offset=i * incX],
#   element (i, j) of a matrix A is A[unsafe_offset=i * incRow + j * incCol].

# double *x and const double *x
comptime Ptr = MutPointer[Float64, MutUntrackedOrigin]
comptime ConstPtr = ImmPointer[Float64, ImmUntrackedOrigin]


# the pointer to the elements of a list
def ptr(mut x: List[Float64]) -> Ptr:
    return x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


# x, right-aligned in a field of the given width
def pad(x: Float64, width: Int) -> String:
    var s = String(x)
    while s.byte_length() < width:
        s = " " + s
    return s


def print_vector(n: Int, x: ConstPtr, incX: Int):
    for i in range(n):
        print(pad(x[unsafe_offset=i * incX], 6), end="")
    print()


# x <- alpha x
def scal(n: Int, alpha: Float64, x: Ptr, incX: Int):
    for i in range(n):
        x[unsafe_offset=i * incX] *= alpha


# y <- y + alpha x
def axpy(n: Int, alpha: Float64, x: ConstPtr, incX: Int, y: Ptr, incY: Int):
    for i in range(n):
        y[unsafe_offset=i * incY] += alpha * x[unsafe_offset=i * incX]


# x^T y
def dot(n: Int, x: ConstPtr, incX: Int, y: ConstPtr, incY: Int) -> Float64:
    var s = 0.0
    for i in range(n):
        s += x[unsafe_offset=i * incX] * y[unsafe_offset=i * incY]
    return s


# A(i, j) = i * n + j + 1, so the elements are numbered row by row
def init_matrix(m: Int, n: Int, A: Ptr, incRow: Int, incCol: Int):
    for j in range(n):
        for i in range(m):
            A[unsafe_offset=i * incRow + j * incCol] = Float64(i * n + j + 1)


def print_matrix(m: Int, n: Int, A: ConstPtr, incRow: Int, incCol: Int):
    for i in range(m):
        for j in range(n):
            print(pad(A[unsafe_offset=i * incRow + j * incCol], 6), end="")
        print()
