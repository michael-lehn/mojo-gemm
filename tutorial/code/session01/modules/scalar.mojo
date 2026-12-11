# A module: a Mojo file without main whose functions are imported elsewhere.


def axpy1(alpha: Float64, x: Float64, y: Float64) -> Float64:
    return alpha * x + y
