# Machine epsilon: the smallest power of two eps with 1 + eps != 1.


def eps64() -> Float64:
    var eps: Float64 = 1.0
    while 1.0 + eps / 2 != 1.0:
        eps /= 2
    return eps


def eps32() -> Float32:
    var eps: Float32 = 1.0
    while 1.0 + eps / 2 != 1.0:
        eps /= 2
    return eps


def main():
    print("eps for Float64:", eps64())
    print("eps for Float32:", eps32())
