# A vector view that tells the compiler which value it refers to.


@fieldwise_init
struct View[origin: MutOrigin](ImplicitlyCopyable):
    var length: Int
    var data: MutPointer[Float64, Self.origin]
    var inc: Int

    def __getitem__(self, i: Int) -> Float64:
        return self.data[unsafe_offset=i * self.inc]

    def __setitem__(self, i: Int, value: Float64):
        self.data[unsafe_offset=i * self.inc] = value

    def block(self, i: Int) -> Self:
        var p = self.data.unsafe_offset(i * self.inc)
        return Self(self.length - i, p, self.inc)

    def dim(self, n: Int) -> Self:
        return Self(n, self.data, self.inc)


# a view of all elements of x
def view(mut x: List[Float64]) -> View[origin_of(x)]:
    return View(len(x), x.unsafe_ptr(), 1)


# y <- y + alpha x
def axpy(alpha: Float64, x: View, y: View):
    for i in range(x.length):
        y[i] = y[i] + alpha * x[i]
