# A vector with the element type as a compile-time parameter.

from std.memory.alloc import alloc, dealloc, Allocation, Layout


struct DenseVector[T: DType](
    not Deinitable else "call free() to release the vector", Movable
):
    comptime DataPtr = MutPointer[Scalar[Self.T], MutUntrackedOrigin]

    var length: Int
    var storage: Allocation[Scalar[Self.T]]

    def __init__(out self, length: Int):
        self.length = length
        self.storage = alloc(Layout[Scalar[Self.T]](count=length))

    def free(deinit self):
        dealloc(self.storage^)

    def data(self, offset: Int = 0) -> Self.DataPtr:
        return (
            self.storage.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(offset)
        )

    def __getitem__(self, i: Int) -> Scalar[Self.T]:
        return self.data(i)[]

    def __setitem__(mut self, i: Int, value: Scalar[Self.T]):
        self.data(i)[] = value


# x(i) = i + 1
def init_vector[T: DType](mut x: DenseVector[T]):
    for i in range(x.length):
        x[i] = Scalar[T](i + 1)


def print_vector[T: DType](x: DenseVector[T]):
    for i in range(x.length):
        print(" ", x[i], end="")
    print()
