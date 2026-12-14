# A vector that owns its elements: the memory is kept in an Allocation,
# which owns it, like a std::unique_ptr in C++.

from std.memory.alloc import alloc, dealloc, Allocation, Layout

comptime PtrFloat64 = MutPointer[Float64, MutUntrackedOrigin]


struct DenseVector(Movable, Sized):
    var _storage: Allocation[Float64]  # owns the elements
    var _length: Int

    def __init__(out self, length: Int):
        self._storage = alloc(Layout[Float64](count=length))
        self._length = length

    # the destructor gives the memory back
    def __deinit__(deinit self):
        dealloc(self._storage^)

    # len(x)
    def __len__(self) -> Int:
        return self._length

    # pointer to element offset; mutable even for an immutable self, like
    # double *data() const in C++
    def data(self, offset: Int = 0) -> PtrFloat64:
        return (
            self._storage.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(offset)
        )

    def __getitem__(self, i: Int) -> Float64:
        return self.data(i)[]

    def __setitem__(mut self, i: Int, value: Float64):
        self.data(i)[] = value


# x(i) = i + 1
def init_vector(mut x: DenseVector):
    for i in range(len(x)):
        x[i] = Float64(i + 1)


def print_vector(x: DenseVector):
    for i in range(len(x)):
        print(" ", x[i], end="")
    print()
