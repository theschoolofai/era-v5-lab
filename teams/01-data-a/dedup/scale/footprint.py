"""Resident size and owned memory of a process, for the memory samplers in run_e0.py and e1_e3_bands.py.

  rss_bytes, owned_bytes = footprint.read(pid)

macOS: libproc's proc_pid_rusage (no root needed for the user's own processes). Resident size counts clean file-backed
pages, such as pages of memory-mapped files that were read; owned is the physical footprint, the process's own (dirty,
private, compressed) memory, which leaves them out.
Linux: /proc/<pid>/status. Resident size is VmRSS; owned is RssAnon, the process's anonymous memory (heap, arrays). The
rest of VmRSS is RssFile (file-backed pages) and RssShmem. A page a forked child still shares with its parent counts in
the RssAnon of both.
"""
import re
import sys

_VMRSS = re.compile(r"^VmRSS:\s+(\d+) kB$", re.M)
_RSSANON = re.compile(r"^RssAnon:\s+(\d+) kB$", re.M)


def parse_status(text):
    """(VmRSS, RssAnon) in bytes from the text of a Linux /proc/<pid>/status. A process that has exited (a zombie) has
    neither line, so that raises OSError, as a missing process does."""
    rss, anon = _VMRSS.search(text), _RSSANON.search(text)
    if rss is None or anon is None:
        raise OSError("no VmRSS/RssAnon in /proc/<pid>/status: the process has exited")
    return int(rss.group(1)) * 1024, int(anon.group(1)) * 1024


if sys.platform == "darwin":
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

elif sys.platform.startswith("linux"):
    def read(pid):
        with open(f"/proc/{int(pid)}/status", encoding="ascii", errors="replace") as f:
            return parse_status(f.read())

else:
    def read(pid):
        raise OSError(f"footprint.read supports macOS and Linux, not {sys.platform}")


if __name__ == "__main__":
    import os
    import numpy as np
    r0, f0 = read(os.getpid())
    a = np.ones(200 * 2**20 // 8)  # 200 MiB of private memory
    r1, f1 = read(os.getpid())
    print(f"rss +{(r1 - r0) / 2**20:.0f} MiB, owned +{(f1 - f0) / 2**20:.0f} MiB (expect about +200 each)")
