# Views of a vector: one block of memory, different pointers and strides.

from blas import ptr, print_vector, scal, axpy, dot


def main():
    var data: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    var x = ptr(data)

    print_vector(8, x, 1)  # the whole vector
    print_vector(4, x, 2)  # every second element
    print_vector(4, x.unsafe_offset(1), 2)  # ... starting at element 1
    print_vector(3, x.unsafe_offset(2), 1)  # elements 2, 3, 4
    print_vector(8, x.unsafe_offset(7), -1)  # backwards

    scal(4, 10.0, x.unsafe_offset(1), 2)  # odd elements times 10
    print_vector(8, x, 1)

    axpy(4, 1.0, x, 2, x.unsafe_offset(1), 2)  # odd elements += even ones
    print_vector(8, x, 1)

    print("dot =", dot(4, x, 2, x.unsafe_offset(1), 2))
    print(data)  # important: data must live until here (see I.4.5)
