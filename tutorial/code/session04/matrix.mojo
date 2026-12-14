# Views of a matrix: one block of memory, different pointers and strides.

from blas import ptr, init_matrix, print_matrix, print_vector


def main():
    var m = 3
    var n = 4
    var data = List[Float64](unsafe_uninit_length=m * n)
    var A = ptr(data)

    print("A, stored column by column:")
    init_matrix(m, n, A, 1, m)
    print_matrix(m, n, A, 1, m)
    print("memory:", data)

    print("A, stored row by row:")
    init_matrix(m, n, A, n, 1)
    print_matrix(m, n, A, n, 1)
    print("memory:", data)

    var incRow = n
    var incCol = 1
    print("A^T:")
    print_matrix(n, m, A, incCol, incRow)
    print("the 2 x 2 block starting at A(1, 2):")
    print_matrix(2, 2, A.unsafe_offset(1 * incRow + 2 * incCol), incRow, incCol)
    print("row 1:")
    print_vector(n, A.unsafe_offset(1 * incRow), incCol)
    print("column 2:")
    print_vector(m, A.unsafe_offset(2 * incCol), incRow)
    print("diagonal:")
    print_vector(min(m, n), A, incRow + incCol)
    _ = data^  # important: data must live until here (see I.4.5)
