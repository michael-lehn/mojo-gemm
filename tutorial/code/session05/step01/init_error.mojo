# A constructor that forgets a field.


comptime PtrFloat64 = MutPointer[Float64, MutUntrackedOrigin]


struct DenseVector:
    var _data: PtrFloat64
    var _length: Int

    def __init__(out self, length: Int):
        self._length = length


def main():
    var x = DenseVector(5)
    print(x._length)
