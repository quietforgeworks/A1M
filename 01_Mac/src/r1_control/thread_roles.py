"""macOS per-thread scheduling hints. No process-wide priority changes."""
import sys
import ctypes
try:
    _set=ctypes.CDLL(None).pthread_set_qos_class_self_np if sys.platform=='darwin' else None
except (OSError,AttributeError):
    _set=None

def schedule(role):
    if _set is None:return
    try:_set({'writer':0x21,'vision':0x19,'display':0x15,'preview':0x11}[role],0)
    except (OSError,ValueError,ctypes.ArgumentError):pass
