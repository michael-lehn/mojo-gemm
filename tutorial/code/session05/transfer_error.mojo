def consume(var x: List[Float64]):
    print(len(x))


def main():
    var x: List[Float64] = [1.0, 2.0]
    consume(x)  # last use of x, but a List is not implicitly copyable
