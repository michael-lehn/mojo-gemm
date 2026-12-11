from traits import Vector


# all methods of a Vector, but Vector is not declared
@fieldwise_init
struct Twos(ImplicitlyCopyable):
    comptime dtype = DType.float64
    var length: Int

    def __len__(self) -> Int:
        return self.length

    def __getitem__(self, i: Int) -> Float64:
        return 2


def print_vector[V: Vector](x: V):
    for i in range(len(x)):
        print(" ", x[i], end="")
    print()


def main():
    print_vector(Twos(3))
