# Three blocks of 8 bytes, then the pool is exhausted; a block that is
# returned comes back.
from block_pool import BlockPool


def main():
    var pool = BlockPool(8, 3)
    var a = pool.allocate()
    var b = pool.allocate()
    var c = pool.allocate()
    print(
        "three blocks:",
        Bool(a),
        Bool(b),
        Bool(c),
        " a fourth:",
        Bool(pool.allocate()),
    )
    print(
        "16 bytes apart:",
        Int(b.value()) - Int(a.value()),
        Int(c.value()) - Int(b.value()),
    )
    pool.deallocate(b.value())
    var d = pool.allocate()
    print("b comes back:", Int(d.value()) == Int(b.value()))
