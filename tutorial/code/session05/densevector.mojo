# Vectors as in hpc1-lib:
#
#   DenseVector            owns its elements
#   DenseVectorView        refers to elements owned by someone else
#   DenseVectorConstView   the same, but read-only

comptime Ptr = MutPointer[Float64, MutUntrackedOrigin]
comptime ConstPtr = ImmPointer[Float64, ImmUntrackedOrigin]


@fieldwise_init
struct DenseVectorConstView(ImplicitlyCopyable):
    var length: Int
    var data: ConstPtr
    var inc: Int

    # a DenseVectorView can be used where a DenseVectorConstView is expected
    @implicit
    def __init__(out self, x: DenseVectorView):
        self = DenseVectorConstView(x.length, x.data, x.inc)

    def __getitem__(self, i: Int) -> Float64:
        return self.data[unsafe_offset=i * self.inc]

    def block(self, i: Int) -> DenseVectorConstView:
        var p = self.data.unsafe_offset(i * self.inc)
        return DenseVectorConstView(self.length - i, p, self.inc)

    def dim(self, n: Int) -> DenseVectorConstView:
        return DenseVectorConstView(n, self.data, self.inc)


@fieldwise_init
struct DenseVectorView(ImplicitlyCopyable):
    var length: Int
    var data: Ptr
    var inc: Int

    def __getitem__(self, i: Int) -> Float64:
        return self.data[unsafe_offset=i * self.inc]

    def __setitem__(self, i: Int, value: Float64):
        self.data[unsafe_offset=i * self.inc] = value

    def block(self, i: Int) -> DenseVectorView:
        var p = self.data.unsafe_offset(i * self.inc)
        return DenseVectorView(self.length - i, p, self.inc)

    def dim(self, n: Int) -> DenseVectorView:
        return DenseVectorView(n, self.data, self.inc)

    def const_view(self) -> DenseVectorConstView:
        return DenseVectorConstView(self)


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

    # a writable view: only of a mutable vector
    def view(mut self) -> DenseVectorView:
        var p = self.data.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        return DenseVectorView(self.length, p, 1)

    # a read-only view: of any vector
    def const_view(self) -> DenseVectorConstView:
        var p = self.data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        return DenseVectorConstView(self.length, p, 1)


# x(i) = i + 1
def init_vector(x: DenseVectorView):
    for i in range(x.length):
        x[i] = Float64(i + 1)


def print_vector(x: DenseVectorConstView):
    for i in range(x.length):
        print(" ", x[i], end="")
    print()


# x^T y
def dot(x: DenseVectorConstView, y: DenseVectorConstView) -> Float64:
    var s = 0.0
    for i in range(x.length):
        s += x[i] * y[i]
    return s
