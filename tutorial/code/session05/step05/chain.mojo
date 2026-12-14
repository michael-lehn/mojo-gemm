# Chains of views: does the compiler combine them into one view?

from vector import DenseVector, DenseVectorView


@no_inline
def blocks_const(y: DenseVectorView) -> DenseVectorView:
    return y.block(0).block(1).block(2)


@no_inline
def block_const(y: DenseVectorView) -> DenseVectorView:
    return y.block(3)


@no_inline
def blocks(y: DenseVectorView, a: Int, b: Int, c: Int) -> DenseVectorView:
    return y.block(a).block(b).block(c)


@no_inline
def block_sum(y: DenseVectorView, a: Int, b: Int, c: Int) -> DenseVectorView:
    return y.block(a + b + c)


@no_inline
def block_dim(y: DenseVectorView, i: Int, n: Int) -> DenseVectorView:
    return y.block(i).dim(n)


def main():
    var x = DenseVector(10)
    var y = x.view()
    print(len(blocks_const(y)), len(block_const(y)))
    print(len(blocks(y, 1, 2, 3)), len(block_sum(y, 1, 2, 3)))
    print(len(block_dim(y, 2, 3)))
    _ = x
