from traits import Vector


# e_k: the unit vector k of length n, without storing it
@fieldwise_init
struct UnitVector[T: DType](ImplicitlyCopyable, Vector):
    comptime dtype = Self.T
    var length: Int
    var k: Int

    def __len__(self) -> Int:
        return self.length

    def __getitem__(self, i: Int) -> Scalar[Self.T]:
        return 1 if i == self.k else 0


# any vector
def print_vector[V: Vector](x: V):
    for i in range(len(x)):
        print(" ", x[i], end="")
    print()


def main():
    print_vector(UnitVector[DType.float64](5, 2))
    print_vector(UnitVector[DType.int8](3, 0))
