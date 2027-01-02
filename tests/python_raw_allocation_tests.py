"""The check that buffers are allocated where the memory plan sees them
(.github/check_raw_allocations.py)"""

import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(ROOT, ".github", "check_raw_allocations.py")

pytestmark = pytest.mark.skipif(not os.path.exists(SCRIPT),
                                reason="not run from a source tree")


def check(root):
    return subprocess.run([sys.executable, SCRIPT, str(root)],
                          capture_output=True, text=True)


def test_the_sources_allocate_only_where_the_plan_sees_it():
    result = check(ROOT)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("line, kind", [
    ("double * buffer = static_cast<double *>(malloc(8 * n));", "malloc"),
    ("void * p = std::aligned_alloc(64, bytes);", "malloc"),
    ("posix_memalign(&p, 64, bytes);", "malloc"),
    ("cudaMalloc(&p, bytes);", "device allocation"),
    ("hipMalloc(&p, bytes);", "device allocation"),
    ("GPU_MALLOC(&p, bytes);", "device allocation"),
    ("auto * values = new Real[n];", "array new"),
    ("T * values{new std::complex<double>[n]};", "array new"),
    ("auto ** rows = new double*[n];", "array new"),
    ("auto ** rows = new const Real * [n];", "array new"),
    ("auto * values = new(std::nothrow) Real[n];", "array new"),
    ("auto * values = new (double[8]);", "array new"),
    ("auto ** rows = new (double*[n]);", "array new"),
    ("auto * values = new (std::align_val_t{64}) double[8];", "array new"),
    ("auto * values = new (std::align_val_t(64), std::nothrow) Real[n];",
     "array new"),
    ("auto * values = new decltype(value)[n];", "array new"),
    ("auto * values = new std::remove_cv_t<decltype(f(x))>[n];",
     "array new"),
    # markers of comments and strings that are none
    ('const char * url = "https://example.org"; auto * p = malloc(8);',
     "malloc"),
    ('auto a = "/*"; auto * p = malloc(8); auto b = "*/";', "malloc"),
    ("char quote = '\"'; auto * p = malloc(8); char other = '\"';",
     "malloc"),
    ('auto raw = R"(a " quote)"; auto * p = malloc(8); auto b = "";',
     "malloc"),
    ("auto n = 1'000; auto * p = malloc(8); auto m = 1'000;", "malloc"),
    # one allocation on several lines is reported where it starts
    ("auto * p = malloc\n    (8);", "malloc"),
    ("cudaMalloc\n    (&p, bytes);", "device allocation"),
    ("auto * values = new\n    Real[n];", "array new"),
    ("auto * values = new Real\n    [n];", "array new"),
])
def test_a_raw_allocation_is_found(tmp_path, line, kind):
    source = tmp_path / "src" / "libmugrid" / "operators"
    source.mkdir(parents=True)
    (tmp_path / "language_bindings" / "python").mkdir(parents=True)
    (source / "kernel.cc").write_text(f"void f() {{\n    {line}\n}}\n")
    result = check(tmp_path)
    assert result.returncode == 1
    assert f"src/libmugrid/operators/kernel.cc:2: {kind}" in result.stdout


@pytest.mark.parametrize("line", [
    "// the buffer used to come from malloc(bytes)",
    "/* new Real[n] was here */",
    'throw RuntimeError("cudaMalloc(bytes) failed");',
    "auto field{std::make_unique<Field>(name)};",
    "Array<Real> work{\"work-area\", n};",
    "void * p{device_allocate(bytes, \"halo-buffer\")};",
    "std::array<Real, 3> renewed[2];",
    "this->my_malloc_count(n);",
    "// it's gone: malloc(bytes), isn't it",
    'auto text = R"(one " quote and malloc(8))";',
    "auto * one = new Real{values[0]};",
    "auto * one = new Real(values[0]);",
    "auto * one = new Real;\n    values[0] = 1;",
    # constructs in memory that is there already
    "new (slots[i]) Field{name};",
    "new (buffer) Real[n];",
    "auto * one = new decltype(value)(values[0]);",
])
def test_what_is_no_raw_allocation_passes(tmp_path, line):
    source = tmp_path / "src" / "libmugrid" / "operators"
    source.mkdir(parents=True)
    (tmp_path / "language_bindings" / "python").mkdir(parents=True)
    (source / "kernel.cc").write_text(f"void f() {{\n    {line}\n}}\n")
    result = check(tmp_path)
    assert result.returncode == 0, result.stdout


def test_the_places_that_allocate_are_exempt(tmp_path):
    source = tmp_path / "src" / "libmugrid" / "memory"
    source.mkdir(parents=True)
    (tmp_path / "language_bindings" / "python").mkdir(parents=True)
    (source / "device_alloc.cc").write_text("void * p = malloc(8);\n")
    assert check(tmp_path).returncode == 0
    (source / "other.cc").write_text("void * p = malloc(8);\n")
    assert check(tmp_path).returncode == 1
