# A List cannot be copied implicitly.


def main():
    var x: List[Float64] = [1.0, 2.0]
    var y = x
    y[0] = 42.0
    print(x, y)
