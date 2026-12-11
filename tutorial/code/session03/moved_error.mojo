# After a transfer with ^ the variable is no longer valid.


def main():
    var a: List[Float64] = [1.0, 2.0]
    var b = a^
    print(b)
    print(a)
