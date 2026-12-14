# ref takes the caller's value by reference: mutable if the caller's value
# is mutable, immutable otherwise.  larger() returns a reference to x or
# to y, so its origin is the union of both.
def larger(ref x: Float64, ref y: Float64) -> ref[x, y] Float64:
    if x >= y:
        return x
    return y


def show(a: Float64, b: Float64):  # a and b are immutable here
    print("larger:", larger(a, b))


def main():
    var a = 1.0
    var b = 3.0
    larger(a, b) = 0.0  # a and b are mutable, so is the reference
    print("a =", a, " b =", b)
    show(a, b)
