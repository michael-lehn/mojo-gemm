def foo(ref x: List[Float64], p: Pointer[Float64, origin_of(x)]):
    print("x =", x, " p[1] =", p[unsafe_offset=1])


def bar(x: List[Float64]):  # x is immutable here, and so is the pointer
    foo(x, x.unsafe_ptr())


def main():
    var x: List[Float64] = [1.0, 2.0, 3.0]
    bar(x)
