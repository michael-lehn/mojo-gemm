# Indexing and arithmetic as in C still compile, with warnings.


def main():
    var x: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var p = x.unsafe_ptr()
    print(p[2], (p + 3)[])
