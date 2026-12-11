# Returning a local List needs a transfer: return x^


def iota(n: Int) -> List[Float64]:
    var x = List[Float64](unsafe_uninit_length=n)
    for i in range(n):
        x[i] = Float64(i)
    return x


def main():
    print(iota(3))
