@fieldwise_init
struct Vec(ImplicitlyCopyable):
    var n: Int


def show(x: Vec):
    print("vector of length", x.n)
