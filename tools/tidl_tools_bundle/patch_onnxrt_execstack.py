#!/usr/bin/env python3
"""Clear the executable-stack flag on shared libraries (glibc 2.41+ refuses to load them).

Python equivalent of `patchelf --clear-execstack`, applied to every ELF .so under
onnxruntime/capi and any directories given. Needs: pip install patchelf

    python patch_execstack.py                    # patch onnxruntime/capi
    python patch_execstack.py --check            # report only (exit 1 if any flagged)
    python patch_execstack.py DIR [DIR ...]      # also scan these dirs/files
    python patch_execstack.py --no-onnxruntime DIR
"""

"""
# Additional details on the issue:
# Ubuntu 25.04 and later needs a patch to onnxruntime - this was expected to be fixed in onnxruntime 1.23.0, but it is not, due to various other dependencies. 
# This patch is a workaround for the issue, and will be removed once onnxruntime is updated to a version that does not have this issue.
#
# Every Linux shared library (.so file) contains an ELF program header called PT_GNU_STACK that tells the operating system whether the program's call stack needs permission to execute code.
# In older builds of onnxruntime, one of the underlying object files or assembly routines lacked a .note.GNU-stack section during compilation.
# When the linker built onnxruntime_pybind11_state.so, it defaulted to marking the PT_GNU_STACK header as Read, Write, and Execute (RWE), signaling to Linux that the library requires an executable stack. (In reality, onnxruntime does not need to execute code on the stack—it was just a build artifact)
# In older versions of the GNU C Library (glibc 2.40 and earlier), dlopen would see that onnxruntime requested an executable stack and dynamically switch the entire Python process's stack permissions from RW to RWE on the fly.
# glibc 2.41 removed this behavior. When dlopen sees a mismatch between Python's non-executable stack and onnxruntime's RWE stack requirement, the kernel/loader immediately aborts with Invalid argument
# Note: This is also why patchelf --clear-execstack works without breaking anything—it simply flips that metadata header from RWE back to RW, matching what the library actually needs.
"""

import argparse
import importlib.util
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


def find_patchelf():
    # the pip package installs into the env's bin dir, which may not be on PATH
    paths = [str(Path(sys.executable).parent), sysconfig.get_path("scripts")]
    return next(filter(None, (shutil.which("patchelf", path=p) for p in paths)), None) or shutil.which("patchelf")


def onnxruntime_capi_dir():
    spec = importlib.util.find_spec("onnxruntime")  # find_spec: no import, which can itself fail
    return Path(spec.origin).parent / "capi" if spec and spec.origin else None


def is_elf(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:  # unreadable (permissions etc.) - skip instead of aborting the scan
        return False


def patch_execstack(dirs=(), include_onnxruntime=True, check_only=False):
    """Returns the list of files that had execstack set (and were patched unless check_only)."""
    patchelf = find_patchelf()
    if not patchelf:
        sys.exit("ERROR: patchelf not found. Install it with: python -m pip install patchelf")

    roots = [Path(d) for d in dirs]
    if include_onnxruntime and onnxruntime_capi_dir():
        roots.insert(0, onnxruntime_capi_dir())

    flagged = []
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*.so*"))
        print(f"INFO: scanning {root} ({len(files)} candidates)")
        for so in files:
            if so.is_symlink() or not so.is_file() or not is_elf(so):
                continue
            out = subprocess.run([patchelf, "--print-execstack", str(so)], capture_output=True, text=True)
            if out.stdout.split()[-1:] != ["X"]:  # '-' (cleared) or unreadable
                continue
            flagged.append(so)
            if not check_only:
                subprocess.check_call([patchelf, "--clear-execstack", str(so)])
            print(f"{'EXECSTACK SET' if check_only else 'PATCHED'}: {so}")
    return flagged


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="*", help="extra directories or .so files to scan recursively")
    parser.add_argument("--check", action="store_true", help="only report, do not modify")
    parser.add_argument("--no-onnxruntime", action="store_true", help="skip the installed onnxruntime/capi")
    args = parser.parse_args()

    flagged = patch_execstack(args.dirs, not args.no_onnxruntime, args.check)
    print(f"INFO: {len(flagged)} file(s) {'need patching' if args.check else 'patched'}")
    return 1 if (args.check and flagged) else 0


if __name__ == "__main__":
    sys.exit(main())
