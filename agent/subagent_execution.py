"""Host-owned execution admission for one logical subagent call.

Routing, credentials, model input, and result delivery remain host concerns.
The binding is opt-in and inherited by Hermes' context-preserving executors.
"""

from __future__ import annotations

import enum
import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubagentExecutionRequest:
    """Native identity plus the caller's parent-scoped correlation, when supplied."""

    subagent_id: str
    task_index: int
    correlation_id: str | None = None


class SubagentExecutionPermit(Protocol):
    def finish(self, *, started: bool) -> None:
        """Settle once on the controller or worker thread, after exit or cancellation before start.

        Retain owner attribution from acquire. The original binding may have unwound.
        """


@dataclass(frozen=True)
class SubagentExecutionExit:
    """Receipt keyed by the native ID captured at admission."""

    logical_child_id: str
    started: bool
    usage_status: str
    tokens_used: int | None


class SubagentExecutionExitPermit(SubagentExecutionPermit, Protocol):
    """Optional host extension for provider-backed settlement."""

    def begin_worker(self) -> None:
        """Recheck host admission at the worker boundary, outside the native lock."""

    def final_tokens_used(self) -> int | None:
        """Read complete trusted provider usage for this permit, including any schema repair.

        Return None when evidence is incomplete. This must be a nonblocking local read.
        """

    def finish_exit(self, receipt: SubagentExecutionExit) -> None:
        """Consume the terminal receipt once, in place of finish()."""


class SubagentExecutionPolicy(Protocol):
    def acquire(
        self, request: SubagentExecutionRequest, cancelled: Callable[[], bool],
    ) -> SubagentExecutionPermit | None:
        """Return a permit or refuse. A waiting implementation must observe cancellation."""


class SubagentExecutionPlannedPolicy(SubagentExecutionPolicy, Protocol):
    """Optional host plan validated in the originating parent scope."""

    batch_limit: int

    def plan(self, parent: object, descriptors: list[tuple]) -> tuple[str, ...]:
        """Return one stable ID per (goal, context, role, schema, images) descriptor."""


active_subagent_execution_policy = ContextVar[SubagentExecutionPolicy | None](
    "active_subagent_execution_policy", default=None,
)


_process_policy: SubagentExecutionPolicy | None = None
_process_policy_lock = threading.Lock()

REQUIRE_POLICY_ENV = "PERLICA_SUBAGENT_EXECUTION_POLICY"


def install_process_subagent_execution_policy(policy: SubagentExecutionPolicy | None) -> None:
    """Bind a host policy for every context in this process, or clear it with None.

    Startup auto-resume continues children from its own watcher context, where a scope binding made
    during the original turn is absent. A host that caps children must install its policy here so
    those resumes are admitted by the same policy. A scope binding still wins inside its scope.
    """
    global _process_policy
    with _process_policy_lock:
        _process_policy = policy


class _RefuseUnadmitted:
    """Enforcement is on but no policy reaches this context (e.g. startup auto-resume): refuse."""

    def acquire(self, request, cancelled):
        logger.warning("Subagent execution refused: enforcement is required but no policy is bound")
        return None


def current_subagent_execution_policy() -> SubagentExecutionPolicy | None:
    """The scope binding, else the process policy, else None (no admission check).

    With ``PERLICA_SUBAGENT_EXECUTION_POLICY=required`` in the process environment (set by a host
    that enforces caps, before the gateway starts) a context with neither gets a refusing policy,
    so a detached run never starts unadmitted."""
    policy = active_subagent_execution_policy.get()
    if policy is None:
        policy = _process_policy
    if policy is None and os.environ.get(REQUIRE_POLICY_ENV, "").strip().lower() == "required":
        return _RefuseUnadmitted()
    return policy


@contextmanager
def bind_subagent_execution_policy(policy: SubagentExecutionPolicy) -> Iterator[None]:
    """Bind an optional host policy for the current scope.

    A scope binding alone does not cover runs started outside the scope (startup auto-resume). A
    host that enforces caps must also call ``install_process_subagent_execution_policy`` and start
    the gateway with ``PERLICA_SUBAGENT_EXECUTION_POLICY=required``; without them enforcement is not
    in effect for detached runs."""
    token = active_subagent_execution_policy.set(policy)
    try:
        yield
    finally:
        active_subagent_execution_policy.reset(token)


class StartPhase(str, enum.Enum):
    """Closed phases of one logical child's start.

    Batch ``delegate_tool`` and ``subagent_lifecycle`` both drive one ``SubagentStartup``.
    The receipt bit (``started``), the worker's ``_not_started`` payload, and the public
    lifecycle ``RUNNING`` view are projections of this phase — not three flags written at
    three call sites.
    """

    PENDING = "PENDING"
    RUNNER = "RUNNER"  # an entry has taken the child; lifecycle status is RUNNING
    ADMITTED = "ADMITTED"
    REFUSED = "REFUSED"  # admission refused or cancelled before the worker fence
    FENCED = "FENCED"  # worker passed the start fence; the conversation has not begun
    RECORDED = "RECORDED"  # durable run record write has been invoked
    CONVERSING = "CONVERSING"  # the conversation call has been entered
    NOT_STARTED = "NOT_STARTED"  # the worker will not run a conversation


def not_started_result() -> dict[str, Any]:
    """The one payload a worker returns when it will not start a conversation."""
    return {"interrupted": True, "messages": [], "api_calls": 0, "_not_started": True}


def release_unstarted_claim(child: Any) -> bool:
    """The only claim hand-back for a child whose conversation never kept a run record.

    ``delegate_tool`` (admission refusal) and ``delegate_tool_dispatch`` (a child whose
    runner never started) both come through here. ``release_unstarted`` itself is a no-op
    once ``record_start`` has written the row.
    """
    from tools.delegate_tool_resumable import release_unstarted
    return release_unstarted(child)


class SubagentStartup:
    """Start fence, durable record, claim hand-back, and the lifecycle RUNNING view.

    One object per logical child. The batch runner creates it; the lifecycle runner
    creates it and passes the same object into the batch runner. Transitions below are
    the only writers.

    The receipt bit (``started``) flips in ``begin_conversation``, after the durable
    record write has returned and the start gate is still open. A host recheck that
    returns False refuses the fence the same way an exception does; None still passes.
    A timeout or cancel during the durable write closes the gate, rolls the record
    back, and does not start the conversation.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.phase = StartPhase.PENDING
        self._started = False
        self._not_started = False
        self._runner_entered = False
        self._durable_written = False
        self._start_closed = False
        self._worker_active = False
        self._controller_done = False
        self._cleanup: Callable[[], None] | None = None
        self._listeners: list[Callable[[], None]] = []

    @property
    def started(self) -> bool:
        """Receipt bit. True only after ``begin_conversation`` has entered the call."""
        with self._guard:
            return self._started

    @property
    def not_started(self) -> bool:
        with self._guard:
            return self._not_started

    @property
    def runner_entered(self) -> bool:
        with self._guard:
            return self._runner_entered

    @property
    def durable_written(self) -> bool:
        """True only after the durable-write callback returns. A raised callback leaves this false.

        The phase still moves to ``RECORDED`` when the write is invoked. That bit means the
        attempt happened; this one means the callback returned.
        """
        with self._guard:
            return self._durable_written

    def add_listener(self, listener: Callable[[], None]) -> None:
        with self._guard:
            self._listeners.append(listener)

    def public_state(self) -> str:
        """Lifecycle view both entries publish.

        ``RUNNING`` once a runner owns the child and the start was not refused.
        A fence refusal, or a stop that wins before the conversation, is ``STARTING``
        (receipt bit clear). The receipt bit itself stays false until the conversation
        call is entered, so a stop after the fence does not settle as started.
        """
        with self._guard:
            if not self._runner_entered:
                return "PENDING"
            if self._not_started and not self._started:
                return "STARTING"
            return "RUNNING"

    def enter_runner(self) -> None:
        """Batch and lifecycle entries both call this. A second call on the same object is a no-op."""
        with self._guard:
            if self._runner_entered:
                return
            self._runner_entered = True
            if self.phase is StartPhase.PENDING:
                self.phase = StartPhase.RUNNER
        self._emit()

    def admit(self) -> None:
        with self._guard:
            if self.phase not in (StartPhase.PENDING, StartPhase.RUNNER):
                return
            self._runner_entered = True
            self.phase = StartPhase.ADMITTED
        self._emit()

    def refuse(self) -> None:
        """Admission refused, or cancelled before the worker fence."""
        with self._guard:
            if self._started or self.phase in (
                StartPhase.FENCED, StartPhase.RECORDED, StartPhase.CONVERSING, StartPhase.NOT_STARTED,
            ):
                return
            self._not_started = True
            self._runner_entered = True
            self.phase = StartPhase.REFUSED
        self._emit()

    def begin_worker(
        self,
        recheck: Callable[[], object] | None = None,
        cancelled: Callable[[], bool] | None = None,
        on_unstarted_exit: Callable[[], None] | None = None,
    ) -> bool:
        """Pass the worker start fence. False means the conversation must not start.

        A host recheck that returns False refuses, the same as a recheck that raises.
        None and any other return still pass. The receipt bit stays false: passing the
        fence is not the conversation.
        """
        cancelled = cancelled or (lambda: False)
        on_unstarted_exit = on_unstarted_exit or (lambda: None)
        with self._guard:
            if self.phase in (StartPhase.REFUSED, StartPhase.NOT_STARTED):
                # Terminal. A later fence must not pass, and must not reopen a closed start.
                # REFUSED must also not leave the receipt bit and the not-started bit true together.
                # NOT_STARTED stays closed after a host recheck raises: worker_exited clears
                # _worker_active, so the activity flags alone no longer fail the retry.
                return False
            if self.phase in (StartPhase.FENCED, StartPhase.RECORDED, StartPhase.CONVERSING):
                # A second call must not flip a fence that already passed, and must not
                # clear the receipt bit if the conversation has since begun.
                return False
            blocked = self._start_closed or self._worker_active or cancelled()
            if blocked:
                # A recheck still in flight must not record a refusal over the call that holds it.
                # A closed gate that has not started records NOT_STARTED and stays closed.
                if not self._worker_active:
                    self._not_started = True
                    self.phase = StartPhase.NOT_STARTED
                    self._start_closed = True
                    should_emit = True
                else:
                    should_emit = False
            else:
                should_emit = False
                self._worker_active = True
                if not callable(recheck):
                    self._pass_fence_locked()
                    should_emit = True
                    immediate = True
                else:
                    immediate = False
        if blocked:
            if should_emit:
                self._emit()
            return False
        if immediate:
            self._emit()
            return True
        passed = False
        try:
            # False refuses. None passes. An exception refuses and propagates.
            if recheck() is False:
                return False
            with self._guard:
                # refuse() during the recheck already decided. Passing here would overwrite
                # REFUSED and leave the receipt bit and the not-started bit true together.
                # NOT_STARTED or a closed gate is the same decision: do not pass the fence.
                if (
                    self.phase in (StartPhase.REFUSED, StartPhase.NOT_STARTED)
                    or self._start_closed
                    or cancelled()
                ):
                    return False
                self._pass_fence_locked()
                passed = True
                return True
        finally:
            if not passed:
                with self._guard:
                    if self.phase is not StartPhase.REFUSED:
                        self._not_started = True
                        self.phase = StartPhase.NOT_STARTED
                        self._start_closed = True
                try:
                    on_unstarted_exit()
                finally:
                    self._emit()
            else:
                self._emit()

    def close_start(self) -> bool:
        """Controller is done waiting. Later ``begin_worker`` calls fail. Returns whether a worker is in flight."""
        with self._guard:
            self._start_closed = True
            return self._worker_active

    def record_durable(
        self,
        write: Callable[[], None],
        *,
        on_abandon: Callable[[], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> bool:
        """Invoke the durable run-record write only after the fence. False skips the conversation.

        If the start gate closes or ``cancelled`` becomes true while ``write`` runs, fail
        closed: the gate stays shut, the phase is ``NOT_STARTED``, ``durable_written`` stays
        false, and ``on_abandon`` rolls back a row the write managed to land. A ``write`` that
        raises still propagates; a closed gate rolls the row back first. ``durable_written``
        stays false when ``write`` raises and the gate is still open.
        """
        cancelled = cancelled or (lambda: False)
        with self._guard:
            if self.phase is not StartPhase.FENCED or self._start_closed:
                return False
            self.phase = StartPhase.RECORDED
        raised: BaseException | None = None
        try:
            write()
        except BaseException as exc:
            raised = exc
        with self._guard:
            gate_closed = self._start_closed or cancelled()
            if gate_closed:
                self._not_started = True
                self.phase = StartPhase.NOT_STARTED
                self._start_closed = True
                abandoned = True
            elif raised is None:
                self._durable_written = True
                abandoned = False
            else:
                abandoned = False
        if abandoned and on_abandon is not None:
            try:
                on_abandon()
            except Exception:
                logger.warning("Subagent start-record rollback failed", exc_info=True)
        self._emit()
        if raised is not None:
            raise raised
        return not abandoned

    def begin_conversation(self) -> bool:
        """Enter the conversation call. This is the only place the receipt bit turns true.

        False when the durable write did not return, or the start gate closed during it:
        the child must not be settled as started.
        """
        with self._guard:
            if (
                self.phase is not StartPhase.RECORDED
                or not self._durable_written
                or self._start_closed
                or self._not_started
            ):
                return False
            self._started = True
            self.phase = StartPhase.CONVERSING
        self._emit()
        return True

    def decline_conversation(self) -> dict[str, Any]:
        """Parent stop won before the conversation (the record may already be written).

        The receipt bit stays false unless ``begin_conversation`` already set it. Cleanup
        hands back a claim that this decline rolled off a running row.
        """
        with self._guard:
            self._not_started = True
            self.phase = StartPhase.NOT_STARTED
        self._emit()
        return not_started_result()

    def not_started_result(self) -> dict[str, Any]:
        return not_started_result()

    def release_claim(self, child: Any) -> bool:
        return release_unstarted_claim(child)

    def take_worker_exit(self) -> Callable[[], None] | None:
        with self._guard:
            self._worker_active = False
            cleanup, self._cleanup = self._cleanup, None
            return cleanup

    def take_controller_exit(self, cleanup: Callable[[], None]) -> Callable[[], None] | None:
        """Return ``cleanup`` when this side must run it now, else None (the worker holds it).

        A parent stop after admission and before the worker is submitted closes the fence
        here. When that worker never started, record ``NOT_STARTED`` and publish it before
        ``cleanup`` runs, so the public view leaves ``RUNNING``. An existing ``REFUSED``
        or ``NOT_STARTED`` phase is left as it is.
        """
        publish = False
        with self._guard:
            if self._controller_done:
                return None
            self._controller_done = True
            self._start_closed = True
            if self._worker_active:
                self._cleanup = cleanup
                return None
            if not self._started and self.phase not in (StartPhase.REFUSED, StartPhase.NOT_STARTED):
                self._not_started = True
                self.phase = StartPhase.NOT_STARTED
                publish = True
        if publish:
            self._emit()
        return cleanup

    def _pass_fence_locked(self) -> None:
        # The fence is not the conversation. ``begin_conversation`` sets the receipt bit.
        self.phase = StartPhase.FENCED

    def _emit(self) -> None:
        with self._guard:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener()
            except Exception:
                logger.warning("Subagent startup listener failed", exc_info=True)


active_subagent_startup: ContextVar[SubagentStartup | None] = ContextVar(
    "active_subagent_startup", default=None,
)


@contextmanager
def bind_subagent_startup(startup: SubagentStartup) -> Iterator[SubagentStartup]:
    """Hand this runner the lifecycle entry's machine without a new call keyword.

    The binding is a one-hop handoff. ``take_runner_startup`` clears it once this runner
    owns the machine, so a worker's ``copy_context`` does not carry it into a descendant
    ``delegate_task``. Each descendant starts, cleans up, and settles on its own machine.
    Upstream tests replace ``_run_single_child`` with a narrower callable and never take
    the handoff; a replacement keeps ignoring it.
    """
    token = active_subagent_startup.set(startup)
    try:
        yield startup
    finally:
        active_subagent_startup.reset(token)


def take_runner_startup() -> SubagentStartup | None:
    """Return the bound machine and clear the handoff. None when this runner creates its own.

    A descendant must not see this runner's machine. The worker copies the context, and a
    nested batch would otherwise be rejected by the outer fence and would occupy the outer
    controller callback — the only cleanup and settlement for that outer child.
    """
    bound = active_subagent_startup.get()
    if not isinstance(bound, SubagentStartup):
        return None
    active_subagent_startup.set(None)
    return bound


@dataclass
class SubagentExecution:
    """Permit settlement. Start transitions live on ``startup``, shared with the lifecycle entry."""

    permit: SubagentExecutionPermit | None = None
    request: SubagentExecutionRequest | None = None
    cancelled: Callable[[], bool] = lambda: False
    logical_child_id: str | None = None
    startup: SubagentStartup = field(default_factory=SubagentStartup)
    future_received: bool = field(default=False, init=False)

    def begin_worker(self) -> bool:
        """Pass the host recheck's return value into the start fence.

        False refuses the start the same way a raised recheck does. None still passes.
        """
        recheck = getattr(self.permit, "begin_worker", None) if self.permit is not None else None

        def _recheck() -> object:
            return recheck()

        return self.startup.begin_worker(
            _recheck if callable(recheck) else None, self.cancelled, self.worker_exited,
        )

    def close_start(self) -> bool:
        return self.startup.close_start()

    def worker_exited(self) -> None:
        cleanup = self.startup.take_worker_exit()
        if cleanup is not None:
            self._finish(cleanup)

    def controller_exited(self, cleanup: Callable[[], None]) -> None:
        now = self.startup.take_controller_exit(cleanup)
        if now is not None:
            self._finish(now)

    def _finish(self, cleanup: Callable[[], None]) -> None:
        try:
            cleanup()
        finally:
            self._finish_permit()

    def _finish_permit(self) -> None:
        if self.permit is None or self.request is None:
            return
        started = self.startup.started
        try:
            finish_exit = getattr(self.permit, "finish_exit", None)
            if not callable(finish_exit):
                self.permit.finish(started=started)
                return
            tokens = None
            # A lost submission handle leaves usage unknown even after physical exit.
            if started and self.future_received:
                try:
                    read_tokens = getattr(self.permit, "final_tokens_used", None)
                    value = read_tokens() if callable(read_tokens) else None
                    if type(value) is int and 0 <= value <= (1 << 63) - 1:
                        tokens = value
                except Exception:
                    logger.warning("Subagent final provider usage unavailable")
            finish_exit(SubagentExecutionExit(
                logical_child_id=self.logical_child_id or self.request.subagent_id,
                started=started,
                usage_status=("not_started" if not started else "unknown" if tokens is None else "known"),
                tokens_used=tokens,
            ))
        except Exception:
            logger.error("Subagent execution settlement failed")
