# A vector with the element type as a compile-time parameter.


struct DenseVector[T: DType](Movable):
    var length: Int
    var data: List[Scalar[Self.T]]

    def __init__(out self, length: Int):
        self.length = length
        self.data = List[Scalar[Self.T]](unsafe_uninit_length=length)

    def __getitem__(self, i: Int) -> Scalar[Self.T]:
        return self.data[i]

    def __setitem__(mut self, i: Int, value: Scalar[Self.T]):
        self.data[i] = value


# x(i) = i + 1
def init_vector[T: DType](mut x: DenseVector[T]):
    for i in range(x.length):
        x[i] = Scalar[T](i + 1)


def print_vector[T: DType](x: DenseVector[T]):
    for i in range(x.length):
        print(" ", x[i], end="")
    print()
