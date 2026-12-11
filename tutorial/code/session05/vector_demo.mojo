from vector import DenseVector, init_vector, print_vector


def main():
    var x = DenseVector(5)
    print("length:", x.length)
    init_vector(x)
    print_vector(x)
    x[0] = -1.0
    x[4] += 10.0
    print_vector(x)
