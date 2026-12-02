from max.gpu.host import DeviceContext
from std.sys import has_accelerator

def main() raises:
    print("has_accelerator=", has_accelerator())
    comptime if has_accelerator():
        var ctx = DeviceContext()
        print("device ok")
    else:
        print("no accelerator")
