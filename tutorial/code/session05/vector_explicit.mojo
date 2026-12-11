# The explicit alternative: a vector that must be released with free().


struct DenseVector(
    not Deinitable else "call free() to release the vector", Movable
):
    var length: Int
    var data: List[Float64]

    def __init__(out self, length: Int):
        self.length = length
        self.data = List[Float64](unsafe_uninit_length=length)

    def free(deinit self):
        pass


def main():
    var x = DenseVector(8)
    print("length:", x.length)
