@fieldwise_init
struct Mat(ImplicitlyCopyable):
    var m: Int
    var n: Int


def show(A: Mat):
    print("matrix with", A.m, "rows and", A.n, "columns")
