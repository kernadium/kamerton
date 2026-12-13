"""Private pointer aliases shared only by optimizer device programs."""

from std.memory import Pointer


comptime DeviceFloat32Pointer = Pointer[Float32, MutAnyOrigin]
comptime DeviceInt32Pointer = Pointer[Int32, MutAnyOrigin]
comptime DeviceUInt8Pointer = Pointer[UInt8, MutAnyOrigin]
comptime DeviceUInt32Pointer = Pointer[UInt32, MutAnyOrigin]
comptime DeviceUInt64Pointer = Pointer[UInt64, MutAnyOrigin]
