def larger(ref x: Float64, ref y: Float64) -> ref[x, y] Float64:
    if x >= y:
        return x
    return y


def reset_larger(a: Float64, b: Float64):  # a and b are immutable here
    larger(a, b) = 0.0
