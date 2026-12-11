# The ring test, small enough for ThreadSanitizer: ORDER=release or relaxed.
from std.atomic import Ordering
from std.sys import argv
from ring_test import errors


def main():
    if argv()[1] == "relaxed":
        print("errors with relaxed:", errors[Ordering.RELAXED](64, 100_000))
    else:
        print("errors with release:", errors[Ordering.RELEASE](64, 100_000))
