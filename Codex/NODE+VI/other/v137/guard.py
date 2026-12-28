"""在读取临床文件之前封闭网络。训练和推理进程还会禁止打开新文件。"""
import ctypes as ct
import errno
from pathlib import Path
import runpy
import socket
import sys
if not __debug__:
    raise RuntimeError("禁用断言的模式不允许执行")
lib=ct.CDLL("libseccomp.so.2")
lib.seccomp_init.restype=ct.c_void_p
ctx=ct.c_void_p(lib.seccomp_init(0x7fff0000))
assert ctx.value
for n in ("socket","connect","accept","accept4","bind","listen","sendto","sendmsg","sendmmsg"):
    num=lib.seccomp_syscall_resolve_name(n.encode())
    assert num>=0 and lib.seccomp_rule_add(ctx,0x50000|errno.EACCES,num,0)==0
assert lib.seccomp_load(ctx)==0
lib.seccomp_release(ctx)
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise RuntimeError("网络探针未被拒绝")
sys.argv=sys.argv[1:]
sys.path.insert(0,str(Path(sys.argv[0]).resolve().parent))
runpy.run_path(sys.argv[0],run_name="__main__")
