# print writes a Float64 with too few digits: the string reads back as the
# neighbouring Float64.


def main():
    var x = Float64(2.4495519196041588e16)
    var y = Float64(2.449551919604159e16)
    print(x, y, x == y)
    print(hex(x.to_bits[DType.uint64]()), hex(y.to_bits[DType.uint64]()))
