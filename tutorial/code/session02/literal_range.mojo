# Converting a literal to a machine type is not checked.


def main():
    var i: Int8 = 12345678
    var u: UInt8 = -1
    var n: Int = 2**100
    var x: Float64 = 1e400
    var y: Float32 = 1e-50
    print(i, u, n, x, y)
