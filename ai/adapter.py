"""Select a hardware adapter in the DXGI order used by DirectML."""
import ctypes as ct
import json
import os
import uuid


class Description(ct.Structure):
    _fields_ = [('name', ct.c_wchar * 128), ('vendor', ct.c_uint),
                ('device', ct.c_uint), ('subsystem', ct.c_uint), ('revision', ct.c_uint),
                ('vram', ct.c_size_t), ('system', ct.c_size_t), ('shared', ct.c_size_t),
                ('luid', ct.c_uint * 2), ('flags', ct.c_uint)]


def method(obj, index, *parameters):
    table = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    return ct.WINFUNCTYPE(ct.c_long, ct.c_void_p, *parameters)(table[index])


def best_adapter():
    if os.name != 'nt' or os.getenv('SONGUO_CDR_AI_DEVICE') == 'cpu':
        return None
    factory = ct.c_void_p()
    iid = uuid.UUID('770aae78-f26f-4dba-a829-253c83d1b387').bytes_le
    try:
        if ct.WinDLL('dxgi').CreateDXGIFactory1(iid, ct.byref(factory)) != 0:
            return None
        enumerate_adapter = method(factory, 12, ct.c_uint, ct.POINTER(ct.c_void_p))
        candidates = []
        for index in range(32):
            adapter = ct.c_void_p()
            if enumerate_adapter(factory, index, ct.byref(adapter)) != 0:
                break
            try:
                desc = Description()
                if method(adapter, 10, ct.POINTER(Description))(adapter, ct.byref(desc)) != 0:
                    continue
                if desc.flags & 2 or desc.vendor not in (0x10de, 0x1002, 0x8086):
                    continue
                candidates.append(dict(id=index, name=desc.name, vram=desc.vram >> 20))
            finally:
                method(adapter, 2)(adapter)
        return max(candidates, key=lambda item: item['vram'], default=None)
    except (OSError, AttributeError):
        return None
    finally:
        if factory:
            method(factory, 2)(factory)


if __name__ == '__main__':
    print(json.dumps(best_adapter()))
