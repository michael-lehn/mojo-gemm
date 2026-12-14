# A read-only view with a tracked origin, next to the View of tracked.mojo.

from tracked import View


@fieldwise_init
struct ConstView[origin: ImmOrigin](ImplicitlyCopyable):
    var length: Int
    var data: Pointer[Float64, Self.origin]
    var inc: Int

    # a View converts implicitly; the origin stays, but becomes immutable
    @implicit
    def __init__[o: MutOrigin](out self: ConstView[ImmOrigin(o)], x: View[o]):
        var p = x.data.unsafe_mut_cast[False]()
        self = ConstView(x.length, p.unsafe_origin_cast[ImmOrigin(o)](), x.inc)

    def __getitem__(self, i: Int) -> Float64:
        return self.data[unsafe_offset=i * self.inc]


# x^T y
def dot(x: ConstView, y: ConstView) -> Float64:
    var s = 0.0
    for i in range(x.length):
        s += x[i] * y[i]
    return s


# y <- y + alpha x, with a read-only x
def axpy(alpha: Float64, x: ConstView, y: View):
    for i in range(x.length):
        y[i] = y[i] + alpha * x[i]
