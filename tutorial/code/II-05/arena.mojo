# An arena (bump allocator) over a buffer of the caller: allocation moves an
# offset forward, reset() releases everything at once, and the high-water
# mark tells how large the buffer must be.
from std.collections import Optional


# What a thread needs from an arena (Section "An Arena for Many Threads").
trait Allocator:
    def allocate(
        mut self, size: Int, alignment: Int
    ) -> Optional[Pointer[UInt8, MutUntrackedOrigin]]:
        ...


struct Arena(Allocator):
    comptime BytePtr = Pointer[UInt8, MutUntrackedOrigin]

    var begin: Int  # the address of the buffer
    var capacity: Int
    var offset: Int  # the end of the last block: offset <= capacity
    var high: Int  # the largest offset so far

    def __init__(out self, buffer: Self.BytePtr, capacity: Int):
        self.begin = Int(buffer)
        self.capacity = capacity
        self.offset = 0
        self.high = 0

    # size bytes at an address that is a multiple of alignment (a power of
    # two); None if they do not fit, and then nothing has changed
    def allocate(mut self, size: Int, alignment: Int) -> Optional[Self.BytePtr]:
        # The address, not the offset, must be a multiple of the alignment.
        # -next & (alignment - 1) is the distance up to the next multiple.
        var next = self.begin + self.offset
        var padding = -next & (alignment - 1)
        # offset + padding + size may overflow: compare with what is left
        var left = self.capacity - self.offset
        if padding > left or size > left - padding:
            return None
        self.offset += padding + size
        self.high = max(self.high, self.offset)
        return Self.BytePtr(unsafe_from_address=next + padding)

    def reset(mut self):
        self.offset = 0  # the high-water mark stays

    def used(self) -> Int:
        return self.offset

    def high_water(self) -> Int:
        return self.high
