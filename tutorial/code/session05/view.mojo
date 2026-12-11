# A vector that owns its elements, and views of vectors: element i of a
# view is data[unsafe_offset=i * inc].

comptime Ptr = MutPointer[Float64, MutUntrackedOrigin]


@fieldwise_init
struct DenseVectorView(ImplicitlyCopyable):
    var length: Int
    var data: Ptr
    var inc: Int

    def __getitem__(self, i: Int) -> Float64:
        return self.data[unsafe_offset=i * self.inc]

    def __setitem__(self, i: Int, value: Float64):
        self.data[unsafe_offset=i * self.inc] = value

    # the elements from i on
    def block(self, i: Int) -> DenseVectorView:
        var p = self.data.unsafe_offset(i * self.inc)
        return DenseVectorView(self.length - i, p, self.inc)

    # the first n elements
    def dim(self, n: Int) -> DenseVectorView:
        return DenseVectorView(n, self.data, self.inc)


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

    # a view of all elements; the pointer of an immutable list is
    # immutable, unsafe_mut_cast makes it mutable
    def view(self) -> DenseVectorView:
        var p = self.data.unsafe_ptr().unsafe_mut_cast[True]()
        return DenseVectorView(
            self.length, p.unsafe_origin_cast[MutUntrackedOrigin](), 1
        )


# x(i) = i + 1
def init_vector(x: DenseVectorView):
    for i in range(x.length):
        x[i] = Float64(i + 1)


def print_vector(x: DenseVectorView):
    for i in range(x.length):
        print(" ", x[i], end="")
    print()
