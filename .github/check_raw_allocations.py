#!/usr/bin/env python3
"""
Check that buffers are allocated where the memory plan sees them.

Every buffer of muGrid comes from `Array` or `device_allocate()`, which
report to the memory plan (src/libmugrid/memory/memory_plan.hh): the plan
lists the buffer, and refuses it after `commit()`. A raw allocation elsewhere
would be a buffer that the plan does not know.

This looks for raw allocations in the C++ sources: `malloc` and its
relatives, the device allocators of CUDA and HIP, and array `new`. They are
allowed only in the files that implement the two places, listed in ALLOWED
with the reason. Containers of the standard library are not covered by this
check: a build with MUGRID_COUNT_HEAP_ALLOCATIONS counts what they take
(tests/test_memory_plan.cc).

Usage: check_raw_allocations.py [root]    (exit status 1 if any is found)
"""

import pathlib
import re
import sys

#: Files that may allocate, and why
ALLOWED = {
    "src/libmugrid/memory/array.hh":
        "the allocators behind Array, which reports to the plan",
    "src/libmugrid/memory/device_alloc.cc":
        "device_allocate(), which reports to the plan",
    "src/libmugrid/memory/memory_plan.cc":
        "the counting operator new of MUGRID_COUNT_HEAP_ALLOCATIONS",
    "src/libmugrid/memory/gpu_runtime.hh":
        "defines GPU_MALLOC over the device runtimes, for the two places",
    "src/libmugrid/fft/pocketfft/pocketfft_hdronly.h":
        "third-party FFT backend: its work areas per transform become "
        "caller-provided with the exchange buffers (stage 6 of the redesign)",
}

#: A type in a new expression, such as `const std::array<T, 3> *` or
#: `decltype(value)`
ALLOCATED_TYPE = (r"(?:\bdecltype\s*\((?:[^()]|\([^()]*\))*\)"
                  r"|[\w:<>,*\s])+")

PATTERNS = {
    "malloc": re.compile(
        r"(?<![\w.>])(?:std::)?(?:malloc|calloc|realloc|aligned_alloc|"
        r"posix_memalign|_aligned_malloc)\s*\("),
    "device allocation": re.compile(
        r"\b(?:cudaMalloc\w*|hipMalloc\w*|cudaHostAlloc|hipHostMalloc|"
        r"GPU_MALLOC)\s*\("),
    "array new": re.compile(
        # `new T[n]`, also aligned or nothrow; with any other argument it
        # constructs in memory that is there already
        r"\bnew\b(?:\s*\((?:[^()]|\([^()]*\))*\b(?:nothrow|align_val_t)\b"
        r"(?:[^()]|\([^()]*\))*\))?"
        rf"\s*(?:{ALLOCATED_TYPE}\["
        # `new (T[n])`, but not `new (memory[i]) T`
        rf"|\({ALLOCATED_TYPE}\[[^\]]*\]\s*\)(?!\s*[\w:]))"),
}

#: Comments and literals. They are matched together, as the marker of one
#: means nothing inside another. The quote in 1'000 starts no literal.
COMMENT_OR_LITERAL = re.compile(
    r"/\*.*?\*/"
    r"|//[^\n]*"
    r'|R"(?P<delimiter>[^()\\\s]*)\(.*?\)(?P=delimiter)"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|(?<![0-9a-fA-F])'(?:\\.|[^'\\\n])+'", re.S)

SOURCES = ("src/libmugrid", "language_bindings/python")
SUFFIXES = {".hh", ".cc", ".cu", ".hip", ".cpp", ".h"}


def strip_comments_and_strings(text):
    """Blank out comments and literals, keeping all positions in the text"""
    return COMMENT_OR_LITERAL.sub(
        lambda match: re.sub(r"[^\n]", " ", match.group(0)), text)


def find_raw_allocations(root):
    """[(file, line number, kind, line)] for every raw allocation"""
    root = pathlib.Path(root)
    found = []
    for source in SOURCES:
        for path in sorted((root / source).rglob("*")):
            relative = path.relative_to(root).as_posix()
            if path.suffix not in SUFFIXES or relative in ALLOWED:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            code = strip_comments_and_strings(text)
            lines = text.split("\n")
            # in the whole text, as a call may continue on the next line
            matches = {(code.count("\n", 0, match.start()) + 1, kind)
                       for kind, pattern in PATTERNS.items()
                       for match in pattern.finditer(code)}
            found.extend((relative, number, kind, lines[number - 1].strip())
                         for number, kind in sorted(matches))
    return found


def main(argv):
    root = argv[1] if len(argv) > 1 else pathlib.Path(__file__).parent.parent
    found = find_raw_allocations(root)
    for relative, number, kind, line in found:
        print(f"{relative}:{number}: {kind}: {line}")
    if found:
        print(f"\n{len(found)} raw allocation(s) outside the memory plan. "
              "Use an Array with a label, or device_allocate(bytes, label); "
              "see src/libmugrid/memory/memory_plan.hh.")
        return 1
    print("No raw allocation outside the memory plan.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
