# A function called print hides the builtin print.


def print(x: Int):
    print("an Int:", x)


def main():
    print(42)
