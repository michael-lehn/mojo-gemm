# A pointer into the memory of a List.


def main():
    var x: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var p = x.unsafe_ptr()
    print("p[]                =", p[])
    print("p[unsafe_offset=2] =", p[unsafe_offset=2])

    p[unsafe_offset=2] = 30.0
    var q = p.unsafe_offset(3)
    q[] = 40.0
    print("x                  =", x)
    print("p                  =", p)
    print("q                  =", q)
