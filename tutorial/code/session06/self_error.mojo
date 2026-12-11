struct DenseVector[T: DType](Movable):
    var length: Int
    var data: List[Scalar[T]]

    def __init__(out self, length: Int):
        self.length = length
        self.data = List[Scalar[T]](unsafe_uninit_length=length)


def main():
    var x = DenseVector[DType.float64](4)
    print(x.length)
