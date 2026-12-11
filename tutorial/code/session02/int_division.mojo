# Division with negative operands: literals, Int and Float64.


def main():
    print("literals:", -7 / 2, -7 // 2, -7 % 2)

    var a = -7
    var b = 2
    print("Int:     ", a / b, a // b, a % b)
    print("  (a / b) * b + a % b  =", (a / b) * b + a % b)
    print("  (a // b) * b + a % b =", (a // b) * b + a % b)

    var x = -7.0
    var y = 2.0
    print("Float64: ", x / y, x // y, x % y)
