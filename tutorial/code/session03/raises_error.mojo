# Calling a function that may raise from a function without 'raises'.


def dot(x: List[Float64], y: List[Float64]) raises -> Float64:
    if len(x) != len(y):
        raise Error("dot: lengths differ: ", len(x), " != ", len(y))
    var s = 0.0
    for i in range(len(x)):
        s += x[i] * y[i]
    return s


def main():
    var x: List[Float64] = [1.0, 2.0]
    print(dot(x, x))
