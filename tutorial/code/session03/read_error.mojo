# Old Mojo syntax: the convention 'read' is now called 'imm'.


def first(read x: List[Float64]) -> Float64:
    return x[0]


def main():
    var x: List[Float64] = [1.0, 2.0]
    print(first(x))
