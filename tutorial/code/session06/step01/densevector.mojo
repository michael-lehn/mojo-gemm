# The three vector types of hpc1-lib, written once:
#
#   DenseVector[T]            owns its elements
#   DenseVectorView[T]        refers to elements owned by someone else
#   DenseVectorConstView[T]   the same, but read-only

from std.memory.alloc import alloc, Layout
from traits import Vector


struct DenseVectorBase[T: DType, owning: Bool, mut: Bool](
    Deinitable where not owning,
    ImplicitlyCopyable where not owning,
    Movable,
    Vector,
    Writable,
):
    comptime dtype = Self.T
    # a pointer to the elements, mutable or not, untracked
    comptime Ptr = Pointer[Scalar[Self.T], UntrackedOrigin[mut=Self.mut]]

    var length: Int
    var data: Self.Ptr
    var inc: Int

    # DenseVector(length): allocates, but does not initialize the elements
    def __init__(out self, length: Int) where Self.owning and Self.mut:
        var p = alloc(Layout[Scalar[Self.T]](count=length)).unsafe_leak()
        self.length = length
        self.data = p.unsafe_mut_cast[Self.mut]()
        self.inc = 1

    # a view of elements owned by someone else
    def __init__(
        out self, length: Int, data: Self.Ptr, inc: Int
    ) where not Self.owning:
        self.length = length
        self.data = data
        self.inc = inc

    # a DenseVectorView can be used where a DenseVectorConstView is expected
    @implicit
    def __init__(
        out self, x: DenseVectorBase[Self.T, False, True]
    ) where not Self.owning and not Self.mut:
        self.length = x.length
        self.data = x.data.unsafe_mut_cast[Self.mut]()
        self.inc = x.inc

    # a mutable DenseVector can be used where a DenseVectorView is expected
    @implicit
    def __init__(
        out self, mut x: DenseVectorBase[Self.T, True, True]
    ) where not Self.owning and Self.mut:
        self.length = x.length
        self.data = x.data.unsafe_mut_cast[Self.mut]()
        self.inc = x.inc

    # any DenseVector can be used where a DenseVectorConstView is expected
    @implicit
    def __init__(
        out self, x: DenseVectorBase[Self.T, True, True]
    ) where not Self.owning and not Self.mut:
        self.length = x.length
        self.data = x.data.unsafe_mut_cast[Self.mut]()
        self.inc = x.inc

    # no destructor for the owning vector: it must be released with free()
    def free(deinit self) where Self.owning:
        self.data.unsafe_mut_cast[True]().unsafe_free()

    # print(x): the elements in one line
    def write_to(self, mut writer: Some[Writer]):
        for i in range(self.length):
            writer.write(" ", self[i])

    def __len__(self) -> Int:
        return self.length

    def __getitem__(self, i: Int) -> Scalar[Self.T]:
        return self.data[unsafe_offset=i * self.inc]

    # writing through a view: the view itself does not change
    def __setitem__(
        self, i: Int, value: Scalar[Self.T]
    ) where Self.mut and not Self.owning:
        var p = self.data.unsafe_mut_cast[True]()
        p[unsafe_offset=i * self.inc] = value

    # writing into an owner: the owner changes
    def __setitem__(mut self, i: Int, value: Scalar[Self.T]) where Self.owning:
        var p = self.data.unsafe_mut_cast[True]()
        p[unsafe_offset=i * self.inc] = value

    # views of a view: of the same kind
    def block(self, i: Int) -> Self where not Self.owning:
        var p = self.data.unsafe_offset(i * self.inc)
        return Self(self.length - i, p, self.inc)

    def dim(self, n: Int) -> Self where not Self.owning:
        return Self(n, self.data, self.inc)

    # views of an owning vector: writable, only of a mutable vector; the
    # stride of an owning vector is always 1
    def view(
        mut self,
    ) -> DenseVectorBase[Self.T, False, True] where Self.owning:
        return self.block(0)

    def block(
        mut self, i: Int
    ) -> DenseVectorBase[Self.T, False, True] where Self.owning:
        var p = self.data.unsafe_mut_cast[True]().unsafe_offset(i)
        return DenseVectorBase[Self.T, False, True](self.length - i, p, 1)

    def dim(
        mut self, n: Int
    ) -> DenseVectorBase[Self.T, False, True] where Self.owning:
        var p = self.data.unsafe_mut_cast[True]()
        return DenseVectorBase[Self.T, False, True](n, p, 1)


comptime DenseVector[T: DType] = DenseVectorBase[T, True, True]
comptime DenseVectorView[T: DType] = DenseVectorBase[T, False, True]
comptime DenseVectorConstView[T: DType] = DenseVectorBase[T, False, False]


# x(i) = i + 1
def init_vector[T: DType](x: DenseVectorView[T]):
    for i in range(x.length):
        x[i] = Scalar[T](i + 1)
