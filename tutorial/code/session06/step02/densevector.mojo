# The three vector types of hpc1-lib, written once, for real and complex
# elements:
#
#   DenseVector[T, complex]            owns its elements
#   DenseVectorView[T, complex]        refers to elements owned by someone else
#   DenseVectorConstView[T, complex]   the same, but read-only
#
# A view of complex elements can be conjugated: it then shows conj(x_i).

from std.complex import ComplexScalar
from std.memory.alloc import alloc, Layout
from traits import Vector


# the type of the conjugation flag of a real vector: it takes no space
@fieldwise_init
struct _NoConj(ImplicitlyCopyable):
    pass


struct DenseVectorBase[T: DType, complex: Bool, owning: Bool, mut: Bool](
    Deinitable where not owning,
    ImplicitlyCopyable where not owning,
    Movable,
    Sized,
    Vector where not complex,
    Writable,
):
    comptime dtype = Self.T
    # the element type
    comptime E = ComplexScalar[Self.T] if Self.complex else Scalar[Self.T]
    # a pointer to the elements, mutable or not, untracked
    comptime Ptr = Pointer[Self.E, UntrackedOrigin[mut=Self.mut]]
    # the conjugation flag: a Bool only for complex elements
    comptime Conj = Bool if Self.complex else _NoConj

    var length: Int
    var data: Self.Ptr
    var inc: Int
    var _conj: Self.Conj

    # DenseVector(length): allocates, but does not initialize the elements
    def __init__(out self, length: Int) where Self.owning and Self.mut:
        var p = alloc(Layout[Self.E](count=length)).unsafe_leak()
        self.length = length
        self.data = p.unsafe_mut_cast[Self.mut]()
        self.inc = 1
        self._conj = Self._make_conj(False)

    # a view of elements owned by someone else
    def __init__(
        out self, length: Int, data: Self.Ptr, inc: Int, conj: Bool = False
    ) where not Self.owning:
        self.length = length
        self.data = data
        self.inc = inc
        self._conj = Self._make_conj(conj)

    # a DenseVectorView can be used where a DenseVectorConstView is expected
    @implicit
    def __init__(
        out self, x: DenseVectorBase[Self.T, Self.complex, False, True]
    ) where not Self.owning and not Self.mut:
        self.length = x.length
        self.data = x.data.unsafe_mut_cast[Self.mut]()
        self.inc = x.inc
        self._conj = Self._make_conj(x.conj())

    # a mutable DenseVector can be used where a DenseVectorView is expected
    @implicit
    def __init__(
        out self, mut x: DenseVectorBase[Self.T, Self.complex, True, True]
    ) where not Self.owning and Self.mut:
        self.length = x.length
        self.data = x.data.unsafe_mut_cast[Self.mut]()
        self.inc = x.inc
        self._conj = Self._make_conj(False)

    # any DenseVector can be used where a DenseVectorConstView is expected
    @implicit
    def __init__(
        out self, x: DenseVectorBase[Self.T, Self.complex, True, True]
    ) where not Self.owning and not Self.mut:
        self.length = x.length
        self.data = x.data.unsafe_mut_cast[Self.mut]()
        self.inc = x.inc
        self._conj = Self._make_conj(False)

    # no destructor for the owning vector: it must be released with free()
    def free(deinit self) where Self.owning:
        self.data.unsafe_mut_cast[True]().unsafe_free()

    # the flag as a field value; real vectors are never conjugated
    @staticmethod
    def _make_conj(conj: Bool) -> Self.Conj:
        comptime if Self.complex:
            return rebind[Self.Conj](conj)
        else:
            debug_assert(not conj, "a real vector cannot be conjugated")
            return rebind[Self.Conj](_NoConj())

    # does the view show conj(x_i)?
    def conj(self) -> Bool:
        comptime if Self.complex:
            return rebind[Bool](self._conj)
        else:
            return False

    # e or conj(e), as the view shows it
    def _apply_conj(self, e: Self.E) -> Self.E:
        comptime if Self.complex:
            var z = rebind[ComplexScalar[Self.T]](e)
            if rebind[Bool](self._conj):
                z = z.conj()
            return rebind[Self.E](z)
        else:
            return e

    # print(x): the elements in one line
    def write_to(self, mut writer: Some[Writer]):
        for i in range(self.length):
            writer.write(
                " ", self._apply_conj(self.data[unsafe_offset=i * self.inc])
            )

    def __len__(self) -> Int:
        return self.length

    # x[i] for real elements, as the trait Vector requires it
    def __getitem__(self, i: Int) -> Scalar[Self.T] where not Self.complex:
        return rebind[Scalar[Self.T]](self.data[unsafe_offset=i * self.inc])

    # x[i] for complex elements: conj(x_i) for a conjugated view
    def __getitem__(self, i: Int) -> ComplexScalar[Self.T] where Self.complex:
        var z = rebind[ComplexScalar[Self.T]](
            self.data[unsafe_offset=i * self.inc]
        )
        return z.conj() if self.conj() else z

    # writing through a view: the view itself does not change.  A
    # conjugated view stores conj(value), so that x[i] is value afterwards.
    def __setitem__(
        self, i: Int, value: Self.E
    ) where Self.mut and not Self.owning:
        var p = self.data.unsafe_mut_cast[True]()
        p[unsafe_offset=i * self.inc] = self._apply_conj(value)

    # writing into an owner: the owner changes
    def __setitem__(mut self, i: Int, value: Self.E) where Self.owning:
        var p = self.data.unsafe_mut_cast[True]()
        p[unsafe_offset=i * self.inc] = value

    # views of a view: of the same kind, conjugated or not
    def block(self, i: Int) -> Self where not Self.owning:
        var p = self.data.unsafe_offset(i * self.inc)
        return Self(self.length - i, p, self.inc, self.conj())

    def dim(self, n: Int) -> Self where not Self.owning:
        return Self(n, self.data, self.inc, self.conj())

    # the conjugated view
    def conjugate(self) -> Self where not Self.owning and Self.complex:
        return Self(self.length, self.data, self.inc, not self.conj())

    # views of an owning vector: writable, only of a mutable vector; the
    # stride of an owning vector is always 1
    def view(
        mut self,
    ) -> DenseVectorBase[Self.T, Self.complex, False, True] where Self.owning:
        return self.block(0)

    def block(
        mut self, i: Int
    ) -> DenseVectorBase[Self.T, Self.complex, False, True] where Self.owning:
        var p = self.data.unsafe_mut_cast[True]().unsafe_offset(i)
        return DenseVectorBase[Self.T, Self.complex, False, True](
            self.length - i, p, 1
        )

    def dim(
        mut self, n: Int
    ) -> DenseVectorBase[Self.T, Self.complex, False, True] where Self.owning:
        var p = self.data.unsafe_mut_cast[True]()
        return DenseVectorBase[Self.T, Self.complex, False, True](n, p, 1)

    def conjugate(
        mut self,
    ) -> DenseVectorBase[Self.T, Self.complex, False, True] where (
        Self.owning and Self.complex
    ):
        return self.view().conjugate()


comptime DenseVector[T: DType, complex: Bool = False] = DenseVectorBase[
    T, complex, True, True
]
comptime DenseVectorView[T: DType, complex: Bool = False] = DenseVectorBase[
    T, complex, False, True
]
comptime DenseVectorConstView[
    T: DType, complex: Bool = False
] = DenseVectorBase[T, complex, False, False]


# x(i) = i + 1
def init_vector[T: DType](x: DenseVectorView[T]):
    for i in range(x.length):
        x[i] = Scalar[T](i + 1)
