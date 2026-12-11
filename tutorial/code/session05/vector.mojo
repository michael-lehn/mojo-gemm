# A vector that owns its elements.


struct DenseVector(Movable):
    var length: Int
    var data: List[Float64]

    def __init__(out self, length: Int):
        self.length = length
        self.data = List[Float64](unsafe_uninit_length=length)

    def __getitem__(self, i: Int) -> Float64:
        return self.data[i]

    def __setitem__(mut self, i: Int, value: Float64):
        self.data[i] = value


# x(i) = i + 1
def init_vector(mut x: DenseVector):
    for i in range(x.length):
        x[i] = Float64(i + 1)


def print_vector(x: DenseVector):
    for i in range(x.length):
        print(" ", x[i], end="")
    print()
