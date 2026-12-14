# a list and a pointer into it, with the origin of the list
def foo(x: List[Float64], p: Pointer[Float64, origin_of(x)]):
    print("x =", x, " p[1] =", p[unsafe_offset=1])


def main():
    var x: List[Float64] = [1.0, 2.0, 3.0]
    foo(x, x.unsafe_ptr())
