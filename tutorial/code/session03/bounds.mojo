from std.sys import argv


def main():
    var x: List[Float64] = [1.0, 2.0, 3.0]
    var i = len(argv()) + 2  # 3 without command line arguments
    print("x[", i, "] =", x[i])
