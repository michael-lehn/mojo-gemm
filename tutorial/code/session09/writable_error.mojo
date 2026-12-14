# A trait for vectors that can be written?


trait WritableVector(Sized):
    comptime dtype: DType

    # writing into a view does not change the view: immutable self
    def __setitem__(self, i: Int, value: Scalar[Self.dtype]):
        ...


struct Owner(Movable, WritableVector):
    comptime dtype = DType.float64
    var data: List[Float64]

    def __init__(out self, n: Int):
        self.data = List[Float64](unsafe_uninit_length=n)

    def __len__(self) -> Int:
        return len(self.data)

    def __getitem__(self, i: Int) -> Float64:
        return self.data[i]

    # writing into an owner changes the owner: mut self
    def __setitem__(mut self, i: Int, value: Float64):
        self.data[i] = value


def main():
    var x = Owner(3)
    x[0] = 1.0
    print(x[0])
