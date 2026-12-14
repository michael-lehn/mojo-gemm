# A vector that owns its elements: a pointer and a length, as in C with
# malloc and free.  Fields starting with _ are not meant to be used outside
# the struct.

from std.memory.alloc import alloc, Layout

comptime PtrFloat64 = MutPointer[Float64, MutUntrackedOrigin]


struct DenseVector(Movable, Sized):
    var _data: PtrFloat64  # the elements, allocated with alloc
    var _length: Int

    def __init__(out self, length: Int):
        self._data = (
            alloc(Layout[Float64](count=length))
            .unsafe_leak()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self._length = length

    # the destructor gives the memory back
    def __deinit__(deinit self):
        self._data.unsafe_free()

    # len(x)
    def __len__(self) -> Int:
        return self._length

    def __getitem__(self, i: Int) -> Float64:
        return self._data[unsafe_offset=i]

    def __setitem__(mut self, i: Int, value: Float64):
        self._data[unsafe_offset=i] = value


# x(i) = i + 1
def init_vector(mut x: DenseVector):
    for i in range(len(x)):
        x[i] = Float64(i + 1)


def print_vector(x: DenseVector):
    for i in range(len(x)):
        print(" ", x[i], end="")
    print()
