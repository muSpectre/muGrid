"""
The memory rule of muGrid: every buffer is requested while the problem is set
up, and none afterwards.

Fields and the work areas of operators, exchanges and transforms are the plan.
:func:`plan` lists them, so that a job can be sized. After :func:`commit` a
request for a new buffer raises a ``MemoryError`` or, after
``set_strict(False)``, is granted and recorded (:func:`late_allocations`).
Changing the problem after the commit goes inside :func:`recommit`::

    fields, operators, solver work areas ...
    muGrid.memory.commit()
    solve(...)                        # allocates nothing
    with muGrid.memory.recommit("refine the grid"):
        finer = muGrid.GlobalFieldCollection(...)

Nothing is enforced before :func:`commit` is called.
"""

from contextlib import contextmanager

from . import _muGrid

_memory = _muGrid.memory

commit = _memory.commit
reset = _memory.reset
is_committed = _memory.is_committed
is_strict = _memory.is_strict
set_strict = _memory.set_strict
plan = _memory.plan
nb_bytes = _memory.nb_bytes
late_allocations = _memory.late_allocations
nb_heap_allocations = _memory.nb_heap_allocations


@contextmanager
def recommit(reason=""):
    """Allow new buffers after the commit, and record them with `reason`."""
    scope = _memory._Recommit(reason)
    try:
        yield
    finally:
        del scope


def format_plan():
    """The plan as a table: one line per buffer and the total per space."""
    buffers = plan()
    lines = [f"{b['bytes']:>16,d}  {b['space']:<8}  {b['label']}"
             for b in buffers]
    for space in sorted({b["space"] for b in buffers}):
        lines.append(f"{nb_bytes(space):>16,d}  {space:<8}  total")
    return "\n".join(lines)


__all__ = ["commit", "reset", "is_committed", "is_strict", "set_strict",
           "plan", "nb_bytes", "late_allocations", "nb_heap_allocations",
           "recommit", "format_plan"]
