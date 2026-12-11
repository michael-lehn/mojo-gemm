# scal without 'mut': the argument is immutable.


def scal(alpha: Float64, x: List[Float64]):
    for i in range(len(x)):
        x[i] *= alpha


def main():
    var x: List[Float64] = [1.0, 2.0, 3.0]
    scal(2.0, x)
    print(x)
