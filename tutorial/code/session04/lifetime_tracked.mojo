# A tracked pointer keeps the list alive, but it does not survive a
# reallocation of the list.


def main():
    var x = List[Float64](length=1000, fill=1.0)
    var p = x.unsafe_ptr()
    var y = List[Float64](length=1000, fill=2.0)
    print("p[] =", p[], "  y[0] =", y[0])
    x.append(3.0)
    print("p[] =", p[])
