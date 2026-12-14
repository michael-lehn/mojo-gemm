# A vector that owns its elements, and views of vectors: element i of a
# view is _data[unsafe_offset=i * _inc].

from std.memory.alloc import Allocation, Layout, alloc, dealloc

comptime PtrFloat64 = MutPointer[Float64, MutUntrackedOrigin]


@fieldwise_init
struct DenseVectorView(ImplicitlyCopyable, Sized):
    var _length: Int
    var _data: PtrFloat64
    var _inc: Int

    # a mutable DenseVector can be used where a DenseVectorView is expected
    @implicit
    def __init__(out self, mut x: DenseVector):
        self = x.view()

    def __len__(self) -> Int:
        return self._length

    def __getitem__(self, i: Int) -> Float64:
        return self._data[unsafe_offset=i * self._inc]

    # the type says that the elements can be written, not the mutability
    # of the view itself
    def __setitem__(self, i: Int, v: Float64):
        self._data[unsafe_offset=i * self._inc] = v

    # all elements: a special case of block()
    def view(self) -> DenseVectorView:
        return self.block(0)

    # the elements from i on
    def block(self, i: Int) -> DenseVectorView:
        return DenseVectorView(
            len(self) - i, self._data.unsafe_offset(i * self._inc), self._inc
        )

    # the first n elements
    def dim(self, n: Int) -> DenseVectorView:
        return DenseVectorView(n, self._data, self._inc)


struct DenseVector(Movable, Sized):
    var _storage: Allocation[Float64]  # owns the elements

    def __init__(out self, length: Int):
        self._storage = alloc(Layout[Float64](count=length))

    # the destructor gives the memory back
    def __deinit__(deinit self):
        dealloc(self._storage^)

    def __len__(self) -> Int:
        return len(self._storage)

    # pointer to element offset; mutable even for an immutable self, like
    # double *data() const in C++
    def data(self, offset: Int) -> PtrFloat64:
        return (
            self._storage.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(offset)
        )

    def __getitem__(self, i: Int) -> Float64:
        return self.data(i)[]

    def __setitem__(mut self, i: Int, v: Float64):
        self.data(i)[] = v

    def view(self) -> DenseVectorView:
        return self.block(0)

    def block(self, i: Int) -> DenseVectorView:
        return DenseVectorView(len(self) - i, self.data(i), 1)

    def dim(self, n: Int) -> DenseVectorView:
        return DenseVectorView(n, self.data(0), 1)


# x(i) = i + 1
def init_vector(x: DenseVectorView):
    for i in range(len(x)):
        x[i] = Float64(i + 1)


def print_vector(x: DenseVectorView):
    # x[0] = 42.0 would compile here: the signature cannot say that x is
    # only read
    for i in range(len(x)):
        print(" ", x[i], end="")
    print()
