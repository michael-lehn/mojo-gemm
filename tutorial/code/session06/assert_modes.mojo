def main():
    var n = 3
    assert n == 4, "assert: n must be 4"
    print("assert: not checked")
    debug_assert[assert_mode="safe"](n == 4, "safe: n must be 4")
    print("safe: not checked")
