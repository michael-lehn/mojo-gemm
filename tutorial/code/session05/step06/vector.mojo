# Vectors as in hpc1-lib:
#
#   DenseVector            owns its elements
#   DenseVectorView        refers to elements owned by someone else
#   DenseVectorConstView   the same, but read-only
#
# The type says what may be done with the elements.  A function that only
# reads takes a DenseVectorConstView, a function that writes takes a
# DenseVectorView.

from std.memory.alloc import Allocation, Layout, alloc, dealloc

comptime PtrFloat64 = MutPointer[Float64, MutUntrackedOrigin]
comptime ImmPtrFloat64 = ImmPointer[Float64, ImmUntrackedOrigin]


@fieldwise_init
struct DenseVectorConstView(ImplicitlyCopyable, Sized):
    var _length: Int
    var _data: ImmPtrFloat64
    var _inc: Int

    # any DenseVector can be used where a DenseVectorConstView is expected
    @implicit
    def __init__(out self, x: DenseVector):
        self = DenseVectorConstView(len(x), x.const_data(0), 1)

    # a DenseVectorView can be used where a DenseVectorConstView is expected
    @implicit
    def __init__(out self, x: DenseVectorView):
        self = DenseVectorConstView(len(x), x._data, x._inc)

    def __len__(self) -> Int:
        return self._length

    def __getitem__(self, i: Int) -> Float64:
        return self._data[unsafe_offset=i * self._inc]

    # no __setitem__: the elements cannot be written

    def block(self, i: Int) -> DenseVectorConstView:
        return DenseVectorConstView(
            len(self) - i, self._data.unsafe_offset(i * self._inc), self._inc
        )

    def dim(self, n: Int) -> DenseVectorConstView:
        return DenseVectorConstView(n, self._data, self._inc)


@fieldwise_init
struct DenseVectorView(ImplicitlyCopyable, Sized):
    var _length: Int
    var _data: PtrFloat64
    var _inc: Int

    # only a mutable DenseVector can be used where a DenseVectorView is
    # expected
    @implicit
    def __init__(out self, mut x: DenseVector):
        self = x.view()

    def __len__(self) -> Int:
        return self._length

    def __getitem__(self, i: Int) -> Float64:
        return self._data[unsafe_offset=i * self._inc]

    def __setitem__(self, i: Int, v: Float64):
        self._data[unsafe_offset=i * self._inc] = v

    def block(self, i: Int) -> DenseVectorView:
        return DenseVectorView(
            len(self) - i, self._data.unsafe_offset(i * self._inc), self._inc
        )

    def dim(self, n: Int) -> DenseVectorView:
        return DenseVectorView(n, self._data, self._inc)


struct DenseVector(
    not Deinitable else "call free() to release the vector", Movable, Sized
):
    var _storage: Allocation[Float64]  # owns the elements

    def __init__(out self, length: Int):
        self._storage = alloc(Layout[Float64](count=length))

    # no destructor: the vector must be released explicitly, on every path
    def free(deinit self):
        dealloc(self._storage^)

    def __len__(self) -> Int:
        return len(self._storage)

    # pointer to element offset: mutable only for a mutable vector
    def data(mut self, offset: Int) -> PtrFloat64:
        return (
            self._storage.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(offset)
        )

    # read-only pointer to element offset: for any vector
    def const_data(self, offset: Int) -> ImmPtrFloat64:
        return (
            self._storage.unsafe_ptr()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
            .unsafe_offset(offset)
        )

    def __getitem__(self, i: Int) -> Float64:
        return self.const_data(i)[]

    def __setitem__(mut self, i: Int, v: Float64):
        self.data(i)[] = v

    # writable views: only of a mutable vector
    def view(mut self) -> DenseVectorView:
        return self.block(0)

    def block(mut self, i: Int) -> DenseVectorView:
        return DenseVectorView(len(self) - i, self.data(i), 1)

    def dim(mut self, n: Int) -> DenseVectorView:
        return DenseVectorView(n, self.data(0), 1)


# x(i) = i + 1
def init_vector(x: DenseVectorView):
    for i in range(len(x)):
        x[i] = Float64(i + 1)


def print_vector(x: DenseVectorConstView):
    for i in range(len(x)):
        print(" ", x[i], end="")
    print()


# x^T y
def dot(x: DenseVectorConstView, y: DenseVectorConstView) -> Float64:
    var s = 0.0
    for i in range(len(x)):
        s += x[i] * y[i]
    return s
