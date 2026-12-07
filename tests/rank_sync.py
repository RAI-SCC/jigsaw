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

import sys
import time

import numpy as np
import pytest
from mpi4py import MPI

PASSED, SKIPPED, FAILED = 0, 1, 2
_NAMES = {PASSED: "passed", SKIPPED: "skipped", FAILED: "failed"}
_MAX_TEXT = 4000
_SPIN_SECONDS = 0.005


def outcome_code(report: pytest.TestReport) -> int:
    """Return ``PASSED``, ``SKIPPED`` or ``FAILED`` for a test report."""
    if report.failed:
        return FAILED
    return SKIPPED if report.skipped else PASSED


def _summary(report: pytest.TestReport) -> str:
    """Return the failure (or skip) text of ``report``, truncated."""
    text = str(report.longreprtext).strip()
    if len(text) > _MAX_TEXT:
        text = text[:_MAX_TEXT] + "\n... (truncated)"
    return text


def _abort(comm: MPI.Comm, what: str, timeout: float) -> None:
    """Report the stall on the real stderr and abort every rank."""
    # ``sys.__stderr__``: non-zero ranks have ``sys.stderr`` pointed at /dev/null.
    print(
        f"\n[rank {comm.Get_rank()}] no verdict from all ranks within {timeout:.0f} s "
        f"at {what}: another rank is stuck inside this test or failed in the middle of "
        "a collective. Aborting the job.",
        file=sys.__stderr__,
        flush=True,
    )
    comm.Abort(1)


def reduce_extremes(
    comm: MPI.Comm, local: int, timeout: float, what: str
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
                _abort(comm, what, timeout)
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
    highest, lowest = reduce_extremes(comm, local, timeout, f"{nodeid} ({report.when})")

    if highest == FAILED:
        # Every rank is in this branch, so the gather cannot hang.
        texts = comm.allgather(_summary(report) if local == FAILED else None)
        failing = [r for r, text in enumerate(texts) if text is not None]
        if local == FAILED:
            report.sections.extend(
                (f"failure on rank {r}", texts[r]) for r in failing if r != rank
            )
        else:
            report.outcome = "failed"
            report.longrepr = (
                f"Failed on rank(s) {failing}; rank {rank} {_NAMES[local]} this "
                "phase. The failure on the first failing rank:\n\n"
                f"{texts[failing[0]]}"
            )
    elif lowest != highest:
        codes = comm.allgather(local)
        report.outcome = "failed"
        report.longrepr = (
            "Ranks disagree on the outcome of this phase: "
            + ", ".join(f"rank {r}: {_NAMES[c]}" for r, c in enumerate(codes))
            + ". A rank that skips or passes alone leaves the others waiting in "
            "the next collective."
        )
