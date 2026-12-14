# The builtin print is still there, under its full name.


def print(x: Int):
    std.io.print("an Int:", x)


def main():
    print(42)
    # print("hello") would be an error: the only print here takes an Int
