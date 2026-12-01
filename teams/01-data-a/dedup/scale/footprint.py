"""Resident size and physical footprint of a macOS process, from libproc's proc_pid_rusage (no root needed for the
user's own processes). The physical footprint is the process's own (dirty, private, compressed) memory; resident size
also counts clean file-backed pages, such as pages of memory-mapped files that were read.

  rss_bytes, footprint_bytes = footprint.read(pid)
"""
import ctypes
import ctypes.util

_lib = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")
RUSAGE_INFO_V2 = 2


class RusageInfoV2(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
        "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime",
        "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
        "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten")]


def read(pid):
    info = RusageInfoV2()
    if _lib.proc_pid_rusage(int(pid), RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
        raise OSError(f"proc_pid_rusage failed for {pid}")
    return info.ri_resident_size, info.ri_phys_footprint


if __name__ == "__main__":
    import os
    import numpy as np
    r0, f0 = read(os.getpid())
    a = np.ones(200 * 2**20 // 8)  # 200 MiB of private memory
    r1, f1 = read(os.getpid())
    print(f"rss +{(r1 - r0) / 2**20:.0f} MiB, footprint +{(f1 - f0) / 2**20:.0f} MiB (expect about +200 each)")
