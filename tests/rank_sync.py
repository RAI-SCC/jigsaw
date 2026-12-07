"""Per-test verdicts shared across MPI ranks.

Under ``mpirun`` every rank runs the same tests, but an assertion can fail on a
subset of ranks. The other ranks then carry on into the next collective and wait for
a rank that has already left the test, so the job hangs instead of failing.

After each test phase (setup, call, teardown) every rank contributes its outcome to
an MPI reduction. MPI is used instead of NCCL because NCCL is where a stuck rank is
usually blocked.

* All ranks reach the reduction: they share one verdict. A rank that passed locally
  is marked failed when another rank failed, and the failure text of every failing
  rank is attached to the report, so rank 0 prints all of them.
* A rank never arrives (it is stuck inside the test, typically in a collective that a
  failed rank skipped): the ranks that did arrive abort the whole job after a timeout,
  naming the test, instead of waiting for the scheduler to time the job out.

The reduction itself is a collective: it relies on every rank running the same tests
in the same order, which holds for ``mpirun -n N pytest`` without test reordering.
"""

import os
import sys
import time

import numpy as np
import pytest
from mpi4py import MPI

# FAILED must stay the largest code: the reduction keys off the maximum.
PASSED, SKIPPED, XFAILED, FAILED = 0, 1, 2, 3
_NAMES = {PASSED: "passed", SKIPPED: "skipped", XFAILED: "xfailed", FAILED: "failed"}
_MAX_TEXT = 4000
_SPIN_SECONDS = 0.005


def outcome_code(report: pytest.TestReport) -> int:
    """Return ``PASSED``, ``SKIPPED``, ``XFAILED`` or ``FAILED`` for a test report.

    pytest reports an expected failure as skipped with a ``wasxfail`` attribute;
    it gets its own code so a rank that xfails is not taken to agree with one that
    skips.
    """
    if report.failed:
        return FAILED
    if report.skipped:
        return XFAILED if hasattr(report, "wasxfail") else SKIPPED
    return PASSED


def _summary(report: pytest.TestReport) -> str:
    """Return the failure (or skip) text of ``report``, truncated."""
    text = str(report.longreprtext).strip()
    if len(text) > _MAX_TEXT:
        text = text[:_MAX_TEXT] + "\n... (truncated)"
    return text


def _crash_line(report: pytest.TestReport) -> str:
    """Return ``path:line: first line of the error`` for a failed report."""
    crash = getattr(report.longrepr, "reprcrash", None)
    if crash is not None:
        message = crash.message.splitlines()[0] if crash.message else ""
        path = os.path.relpath(crash.path)
        line = f"{path}:{crash.lineno}: {message}"
        # The crash is the innermost frame, often inside torch; name the test's own
        # line too, which is the first traceback entry.
        entries = getattr(
            getattr(report.longrepr, "reprtraceback", None), "reprentries", []
        )
        loc = getattr(entries[0], "reprfileloc", None) if entries else None
        # ``reprcrash`` paths are absolute, traceback entry paths relative.
        if loc is not None and (os.path.relpath(loc.path), loc.lineno) != (
            path,
            crash.lineno,
        ):
            line += f" (from {os.path.relpath(loc.path)}:{loc.lineno})"
        return line
    lines = str(report.longreprtext).strip().splitlines()
    return lines[-1] if lines else ""


def _rank_lines(failures: dict[int, str]) -> str:
    """One line per distinct crash line, prefixed by the ranks that raised it."""
    by_line: dict[str, list[int]] = {}
    for r, line in failures.items():
        by_line.setdefault(line, []).append(r)
    return "\n".join(
        f"rank{'s' if len(ranks) > 1 else ''} {', '.join(map(str, ranks))}: {line}"
        for line, ranks in by_line.items()
    )


def _abort(comm: MPI.Comm, what: str, timeout: float, status: str) -> None:
    """Report the stall and this rank's own outcome on stderr, then abort every rank."""
    # ``sys.__stderr__``: non-zero ranks have ``sys.stderr`` pointed at /dev/null.
    # The stuck ranks never print, so this rank's own outcome is often the only
    # hint at the cause.
    print(
        f"\n[rank {comm.Get_rank()}] no verdict from all ranks within {timeout:.0f} s "
        f"at {what}: another rank is stuck inside this test or failed in the middle of "
        f"a collective. Aborting the job. This rank {status}",
        file=sys.__stderr__,
        flush=True,
    )
    comm.Abort(1)


def reduce_extremes(
    comm: MPI.Comm, local: int, timeout: float, what: str, status: str = ""
) -> tuple[int, int]:
    """Return the largest and the smallest outcome code over all ranks.

    Parameters
    ----------
    comm : MPI.Comm
        Communicator spanning every rank that runs the tests.
    local : int
        This rank's outcome code.
    timeout : float
        Seconds to wait for the other ranks before aborting the job; ``0`` waits
        forever.
    what : str
        Test and phase, for the abort message.
    status : str
        This rank's own outcome, for the abort message.

    Returns
    -------
    tuple[int, int]
        ``(largest, smallest)`` outcome code.
    """
    send = np.array([local, -local], dtype=np.int32)
    recv = np.empty_like(send)
    request = comm.Iallreduce(send, recv, op=MPI.MAX)
    if timeout > 0:
        start = time.monotonic()
        while not request.Test():
            waited = time.monotonic() - start
            if waited > timeout:
                _abort(comm, what, timeout, status)
            # Ranks of one test finish within microseconds of each other: spin
            # briefly, then poll gently while a slow rank catches up.
            if waited > _SPIN_SECONDS:
                time.sleep(0.0005)
    else:
        request.Wait()
    return int(recv[0]), int(-recv[1])


def sync_report(
    comm: MPI.Comm,
    nodeid: str,
    report: pytest.TestReport,
    timeout: float,
) -> None:
    """Give ``report`` the verdict shared by all ranks, in place.

    Parameters
    ----------
    comm : MPI.Comm
        Communicator spanning every rank that runs the tests.
    nodeid : str
        Test id, for the abort message.
    report : pytest.TestReport
        This rank's report of one phase; modified when the ranks disagree.
    timeout : float
        Seconds to wait for the other ranks before aborting the job.
    """
    rank = comm.Get_rank()
    local = outcome_code(report)
    status = (
        f"failed this phase with:\n  {_crash_line(report)}"
        if local == FAILED
        else f"{_NAMES[local]} this phase."
    )
    highest, lowest = reduce_extremes(
        comm, local, timeout, f"{nodeid} ({report.when})", status
    )

    if highest == FAILED:
        # Every rank is in this branch, so the gather cannot hang. Only the crash
        # line of each failing rank is shared: the full tracebacks are usually the
        # same code path, and printing one per rank multiplies the output.
        crashes = comm.allgather(_crash_line(report) if local == FAILED else None)
        failures = {r: line for r, line in enumerate(crashes) if line is not None}
        others = {r: line for r, line in failures.items() if r != rank}
        first = min(failures)
        # Ranks that did not fail have no traceback of their own: the first failing
        # rank sends its one. Every rank derives the same condition from
        # ``failures``, so either all ranks join the broadcast or none do.
        full = None
        if len(failures) < comm.Get_size():
            full = comm.bcast(_summary(report) if rank == first else None, root=first)
        if local == FAILED:
            if others:
                report.sections.append(("failures on other ranks", _rank_lines(others)))
        else:
            report.outcome = "failed"
            report.longrepr = (
                f"Failed on rank(s) {sorted(failures)}; rank {rank} {_NAMES[local]} "
                f"this phase.\n\n{_rank_lines(failures)}\n\n"
                f"Traceback on rank {first}:\n\n{full}"
            )
    elif lowest != highest:
        codes = comm.allgather(local)
        report.outcome = "failed"
        report.longrepr = (
            "Ranks disagree on the outcome of this phase: "
            + ", ".join(f"rank {r}: {_NAMES[c]}" for r, c in enumerate(codes))
            + ". A rank that skips, xfails or passes alone leaves the others waiting in "
            "the next collective."
        )
