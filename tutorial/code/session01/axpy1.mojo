# One scalar operation, exported under the C name axpy1 with the calling
# convention of C, so that it can be called from C.


@export
def axpy1(alpha: Float64, x: Float64, y: Float64) abi("C") -> Float64:
    var t = alpha * x
    return t + y
