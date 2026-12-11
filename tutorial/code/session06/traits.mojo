# Requirements for vectors, like a concept in C++.


trait Vector(Sized):
    # the element type
    comptime dtype: DType

    # x[i]: the element i
    def __getitem__(self, i: Int) -> Scalar[Self.dtype]:
        ...
