"""Exercise the execution bridge through the host's real child runner.

Ported to Hermes v0.23.5 with the Perlica overlay: config readers are patched in their owner modules, and the
last tests cover the re-ported hunks (continued-child claim hand-back, notifier release, schema retry history).
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict
from types import SimpleNamespace

from agent.subagent_lifecycle import SubagentLaunchRequest, SubagentLifecycleService, SubagentState
from tools import delegate_tool

from agent.subagent_execution import bind_subagent_execution_policy


class Child:
    def __init__(self, responses=("finished",)):
        self._subagent_id = "opaque-child-id"
        self._delegate_depth = 1
        self._delegate_role = "leaf"
        self._interrupt_requested = False
        self.model = "fixture-model"
        self.session_id = "fixture-child-session"
        self.closed = threading.Event()
        self.responses = iter(responses)
        self.calls = 0

    def run_conversation(self, **_kwargs):
        self.calls += 1
        return {
            "final_response": next(self.responses),
            "completed": True,
            "api_calls": 1,
            "messages": [],
        }

    def get_activity_summary(self):
        return {"api_call_count": self.calls}

    def hard_interrupt(self, *_args, **_kwargs):
        self._interrupt_requested = True

    def close(self):
        self.closed.set()


class Policy:
    def __init__(self, *, allow=True, wait=False):
        self.allow = allow
        self.wait = wait
        self.request_seen = threading.Event()
        self.grant = threading.Event()
        self.settled = threading.Event()
        self.requests = []
        self.exits = []

    def acquire(self, request, cancelled):
        self.requests.append(asdict(request))
        self.request_seen.set()
        if self.wait:
            assert self.grant.wait(10)
            assert cancelled()
        return self if self.allow else None

    def finish(self, *, started):
        self.exits.append(started)
        self.settled.set()


def parent():
    return SimpleNamespace(
        session_id="fixture-parent",
        _active_children=[],
        _active_children_lock=threading.Lock(),
        _interrupt_requested=False,
        enabled_toolsets=[],
    )


def run(child, owner):
    return delegate_tool._run_single_child(0, "private synthetic goal", child, owner)


def test_policy_denial_returns_without_starting_child_or_leasing_credentials(monkeypatch):
    child, policy = Child(), Policy(allow=False)
    attempts = []
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (attempts.append(True), None))
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["status"] == "error", result
    assert result["error_code"] == "execution_not_admitted"
    assert policy.requests == [{"subagent_id": "opaque-child-id", "task_index": 0, "correlation_id": None}]
    assert policy.exits == []
    assert not attempts and child.calls == 0 and child.closed.is_set()


def test_cancel_while_queued_returns_granted_permit_without_starting(monkeypatch):
    child, policy = Child(), Policy(wait=True)
    attempts = []
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (attempts.append(True), None))
    with bind_subagent_execution_policy(policy), ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(copy_context().run, run, child, parent())
        try:
            assert policy.request_seen.wait(5)
            child.hard_interrupt()
        finally:
            policy.grant.set()
        assert result.result(timeout=5)["status"] == "interrupted"
    assert policy.exits == [False]
    assert not attempts and child.calls == 0 and child.closed.is_set()


def test_policy_settlement_waits_for_callers_timed_out_running_child(monkeypatch):
    child, policy = Child(), Policy()
    started, allow_exit, unwound = threading.Event(), threading.Event(), threading.Event()
    original_conversation = child.run_conversation

    def run_slow(**kwargs):
        started.set()
        try:
            assert allow_exit.wait(10)
            return original_conversation(**kwargs)
        finally:
            unwound.set()

    child.run_conversation = run_slow
    monkeypatch.setattr("tools.delegate_tool_child_run._get_child_timeout", lambda: 0.5)
    monkeypatch.setattr("tools.delegate_tool_child_run._get_worktree_isolation", lambda: False)
    with bind_subagent_execution_policy(policy), ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(copy_context().run, run, child, parent())
        try:
            assert started.wait(5)
            assert result.result(timeout=5)["status"] == "timeout"
            assert not policy.settled.is_set() and not unwound.is_set()
        finally:
            allow_exit.set()
    assert policy.settled.wait(5)
    assert policy.exits == [True]
    assert unwound.is_set()
    assert child.closed.wait(5)


def test_lifecycle_schema_correction_uses_one_logical_permit(monkeypatch):
    child, policy = Child(("not valid JSON", '{"ok": true}')), Policy()
    child._delegate_output_schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }
    original_conversation = child.run_conversation

    def verify_permit_during_conversation(**kwargs):
        assert len(policy.requests) == 1
        assert not policy.settled.is_set()
        return original_conversation(**kwargs)

    child.run_conversation = verify_permit_during_conversation
    monkeypatch.setattr(delegate_tool, "_build_child_preserving_parent_tools", lambda **_kwargs: child)
    monkeypatch.setattr("tools.delegate_tool_config._resolve_delegation_credentials", lambda *_args: {
        "provider": "fixture", "model": child.model, "base_url": None, "api_key": None, "api_mode": None,
    })
    owner = parent()
    service = SubagentLifecycleService(lambda: owner)
    with bind_subagent_execution_policy(policy):
        handle = service.launch(SubagentLaunchRequest(goal="private synthetic review"))
        terminal = service.wait(handle, timeout_seconds=5)
        assert terminal.state is SubagentState.SUCCEEDED
    assert service.result(handle).usage_metadata["api_calls"] == 2
    assert len(policy.requests) == 1 and child.calls == 2
    assert policy.exits == [True]



def test_stop_between_grant_and_worker_starts_no_conversation(monkeypatch):
    child, policy = Child(), Policy()

    def lease(_child):
        child.hard_interrupt()
        return None, None

    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lease)
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["status"] == "interrupted"
    assert len(policy.requests) == 1 and policy.exits == [False]
    assert child.calls == 0 and child.closed.is_set()


def test_parent_stop_after_admit_before_worker_submit_records_unstarted(monkeypatch):
    """After admission, a parent stop before the worker is submitted records unstarted
    before cleanup runs. The public view leaves RUNNING, and the permit settles once."""
    from agent.subagent_execution import StartPhase, SubagentStartup
    import tools.delegate_tool_child_run as child_run

    child, policy = Child(), Policy()
    child._delegate_run_origin = "auto"
    published = []
    during = {}
    submitted = []

    def lease(_child):
        child._delegate_auto_cancelled = "parent turn stopped before submit"
        return None, None

    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lease)
    original_admit = SubagentStartup.admit

    def admit(self):
        original_admit(self)
        child._observed_startup = self
        self.add_listener(lambda: published.append((self.phase, self.public_state())))

    monkeypatch.setattr(SubagentStartup, "admit", admit)
    original_await = child_run._ChildRun.await_child

    def await_child(self, *args, **kwargs):
        submitted.append(True)
        return original_await(self, *args, **kwargs)

    monkeypatch.setattr(child_run._ChildRun, "await_child", await_child)

    def close():
        startup = child._observed_startup
        during["phase"] = startup.phase
        during["public"] = startup.public_state()
        during["started"] = startup.started
        during["not_started"] = startup.not_started
        during["exits"] = list(policy.exits)
        during["published"] = list(published)
        child.closed.set()

    child.close = close
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert submitted == [] and child.calls == 0 and child.closed.is_set()
    assert during["phase"] is StartPhase.NOT_STARTED
    assert during["public"] == "STARTING" and during["public"] != "RUNNING"
    assert during["started"] is False and during["not_started"] is True
    assert during["exits"] == []
    assert during["published"] == [(StartPhase.NOT_STARTED, "STARTING")]
    assert policy.exits == [False]
    assert result["status"] == "interrupted" and result.get("unstarted_auto") is True, result



def test_managed_cancel_after_initial_turn_skips_schema_repair():
    child, policy = Child(("not valid JSON", '{"ok": true}')), Policy()
    child._delegate_output_schema = {"type": "object", "required": ["ok"]}
    original_conversation = child.run_conversation

    def stop_after_result(**kwargs):
        result = original_conversation(**kwargs)
        child.hard_interrupt()
        return result

    child.run_conversation = stop_after_result
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["schema_valid"] is False
    assert result.get("schema_retries", 0) == 0
    assert child.calls == 1 and policy.exits == [True]



def test_submit_error_after_enqueue_cannot_start_child_late(monkeypatch):
    from tools.daemon_pool import DaemonThreadPoolExecutor

    child, policy = Child(), Policy()
    queued = []

    def queue_and_fail(_executor, fn, *args, **kwargs):
        queued.append((fn, args, kwargs))
        raise RuntimeError("fixture submit error after enqueue")

    monkeypatch.setattr(DaemonThreadPoolExecutor, "submit", queue_and_fail)
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["status"] == "error"
    assert policy.exits == [False]
    fn, args, kwargs = queued[0]
    fn(*args, **kwargs)
    assert child.calls == 0 and policy.exits == [False]


def test_submit_error_after_worker_starts_keeps_permit_until_exit(monkeypatch):
    from tools.daemon_pool import DaemonThreadPoolExecutor

    child, policy = Child(), Policy()
    started, allow_exit, unwound = threading.Event(), threading.Event(), threading.Event()
    original_conversation = child.run_conversation
    original_submit = DaemonThreadPoolExecutor.submit

    def run_slow(**kwargs):
        started.set()
        try:
            assert allow_exit.wait(10)
            return original_conversation(**kwargs)
        finally:
            unwound.set()

    def submit_then_fail(executor, fn, *args, **kwargs):
        original_submit(executor, fn, *args, **kwargs)
        assert started.wait(5)
        raise RuntimeError("fixture submit error after worker start")

    child.run_conversation = run_slow
    monkeypatch.setattr(DaemonThreadPoolExecutor, "submit", submit_then_fail)
    try:
        with bind_subagent_execution_policy(policy):
            assert run(child, parent())["status"] == "error"
        assert not policy.settled.is_set() and not unwound.is_set()
    finally:
        allow_exit.set()
    assert policy.settled.wait(5)
    assert policy.exits == [True] and unwound.is_set()


def test_without_a_bound_policy_the_child_runs_unchanged(monkeypatch):
    child = Child()
    monkeypatch.setattr("tools.delegate_tool_child_run._get_worktree_isolation", lambda: False)
    result = run(child, parent())
    assert result["status"] == "completed", result
    assert child.calls == 1 and "error_code" not in result


def test_refused_continued_child_hands_back_its_durable_claim(monkeypatch):
    child, policy = Child(), Policy(allow=False)
    handed_back = []
    monkeypatch.setattr("tools.delegate_tool_resumable.release_unstarted", lambda c: handed_back.append(c) or True)
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["error_code"] == "execution_not_admitted"
    assert handed_back == [child] and child.calls == 0 and policy.exits == []


def test_refusal_drops_the_background_approval_notifier(monkeypatch):
    import tools.approval as approval

    child, policy = Child(), Policy(allow=False)
    child._approval_delivery_reg = ("fixture-session", "fixture-reg")
    dropped = []
    monkeypatch.setattr(approval, "unregister_gateway_notify", lambda key, reg=None: dropped.append((key, reg)))
    with bind_subagent_execution_policy(policy):
        run(child, parent())
    assert dropped == [("fixture-session", "fixture-reg")]
    assert child._approval_delivery_reg is None


def test_schema_retry_keeps_history_and_contract_under_the_same_permit(monkeypatch):
    child, policy = Child(("not valid JSON", '{"ok": true}')), Policy()
    child._delegate_output_schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    seen = []
    original_conversation = child.run_conversation

    def record(**kwargs):
        seen.append(kwargs)
        assert len(policy.requests) == 1 and not policy.settled.is_set()
        result = original_conversation(**kwargs)
        result["messages"] = [{"role": "user", "content": "first turn"}]
        return result

    child.run_conversation = record
    monkeypatch.setattr("tools.delegate_tool_child_run._get_worktree_isolation", lambda: False)
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["schema_valid"] is True and child.calls == 2
    retry = seen[1]
    assert retry["conversation_history"] == [{"role": "user", "content": "first turn"}]
    assert '"ok"' in str(retry["user_message"])
    assert policy.exits == [True]


def test_process_policy_admits_an_auto_resumed_child_outside_the_turn_context(monkeypatch):
    from contextvars import Context

    from agent.subagent_execution import install_process_subagent_execution_policy

    child, policy = Child(), Policy(allow=False)
    child._delegate_run_origin = "auto"
    install_process_subagent_execution_policy(policy)
    try:
        # The startup watcher runs in a fresh context: no scope binding is visible there.
        result = Context().run(run, child, parent())
    finally:
        install_process_subagent_execution_policy(None)
    assert result["error_code"] == "execution_not_admitted"
    assert policy.requests == [{"subagent_id": "opaque-child-id", "task_index": 0, "correlation_id": None}]
    assert child.calls == 0


def test_scope_binding_wins_over_the_process_policy(monkeypatch):
    from agent.subagent_execution import install_process_subagent_execution_policy

    child, process_policy, scoped = Child(), Policy(allow=False), Policy()
    monkeypatch.setattr("tools.delegate_tool_child_run._get_worktree_isolation", lambda: False)
    install_process_subagent_execution_policy(process_policy)
    try:
        with bind_subagent_execution_policy(scoped):
            result = run(child, parent())
    finally:
        install_process_subagent_execution_policy(None)
    assert result["status"] == "completed" and process_policy.requests == []
    assert scoped.exits == [True]


def test_required_enforcement_refuses_a_detached_child_without_a_policy(monkeypatch):
    from contextvars import Context

    child = Child()
    child._delegate_run_origin = "auto"
    monkeypatch.setenv("PERLICA_SUBAGENT_EXECUTION_POLICY", "required")
    result = Context().run(run, child, parent())
    assert result["error_code"] == "execution_not_admitted"
    assert result["unstarted_auto"] is True  # handed back: the next attempt or its give-up reports
    assert child.calls == 0


def test_cancelled_automatic_attempt_before_admission_stays_silent():
    from agent.subagent_execution import install_process_subagent_execution_policy

    child, policy = Child(), Policy()
    child._delegate_run_origin = "auto"
    child._interrupt_requested = True
    install_process_subagent_execution_policy(policy)
    try:
        result = run(child, parent())
    finally:
        install_process_subagent_execution_policy(None)
    assert result["status"] == "interrupted" and result["unstarted_auto"] is True
    assert child.calls == 0


class ExitPolicy(Policy):
    """Host extension from G1 native 7562ebb2: worker-boundary recheck plus a terminal receipt."""

    def __init__(self, *, recheck_error=None, tokens=None, child=None, **kwargs):
        super().__init__(**kwargs)
        self.recheck_error, self.child, self.receipts, self.closed_at_finish = recheck_error, child, [], []
        if tokens is not None:
            self.final_tokens_used = lambda: tokens

    def begin_worker(self):
        if self.recheck_error is not None:
            raise self.recheck_error

    def finish(self, *, started):
        raise AssertionError("an exit permit settles through finish_exit only")

    def finish_exit(self, receipt):
        self.closed_at_finish.append(self.child.closed.is_set() if self.child else None)
        self.receipts.append(receipt)
        self.settled.set()


def test_option_b_exit_receipt_without_provider_usage_settles_unknown_after_cleanup(monkeypatch):
    child = Child()
    policy = ExitPolicy(child=child)
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["status"] == "completed", result
    assert [asdict(r) for r in policy.receipts] == [
        {"logical_child_id": "opaque-child-id", "started": True, "usage_status": "unknown", "tokens_used": None}
    ]
    # Resources are handed back before the permit settles.
    assert policy.closed_at_finish == [True]
    assert result["logical_child_id"] == "opaque-child-id"


def test_exit_receipt_is_known_only_when_the_permit_supplies_usage(monkeypatch):
    child = Child()
    policy = ExitPolicy(child=child, tokens=7)
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    with bind_subagent_execution_policy(policy):
        assert run(child, parent())["status"] == "completed"
    assert [(r.usage_status, r.tokens_used) for r in policy.receipts] == [("known", 7)]


def test_worker_boundary_recheck_refusal_never_starts_the_child(monkeypatch):
    child = Child()
    policy = ExitPolicy(child=child, recheck_error=RuntimeError("revoked at worker boundary"))
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert child.calls == 0 and child.closed.is_set()
    assert result["status"] != "completed", result
    assert [(r.started, r.usage_status, r.tokens_used) for r in policy.receipts] == [(False, "not_started", None)]


class PlannedPolicy(ExitPolicy):
    batch_limit = 2

    def plan(self, _parent, descriptors):
        return tuple(f"plan-{i}" for i, _ in enumerate(descriptors))


def test_planned_policy_admits_under_the_planned_identity(monkeypatch):
    child = Child()
    policy = PlannedPolicy(child=child)
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    with bind_subagent_execution_policy(policy):
        result = delegate_tool._run_single_child(
            0, "private synthetic goal", child, parent(), planned_child_id="plan-0", correlation_id="ignored")
    assert result["status"] == "completed", result
    assert policy.requests == [{"subagent_id": "opaque-child-id", "task_index": 0, "correlation_id": "plan-0"}]
    assert [r.logical_child_id for r in policy.receipts] == ["plan-0"]
    assert result["logical_child_id"] == "plan-0"


def test_planned_policy_refuses_a_child_outside_the_plan(monkeypatch):
    # A child with no planned ID (e.g. a manual continue) fails closed under a planned policy.
    child = Child()
    policy = PlannedPolicy(child=child)
    attempts = []
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (attempts.append(True), None))
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["error_code"] == "execution_not_admitted"
    assert policy.requests == [] and not attempts and child.calls == 0 and child.closed.is_set()


def test_unplanned_policy_passes_the_lifecycle_correlation_id(monkeypatch):
    child, policy = Child(), Policy()
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    with bind_subagent_execution_policy(policy):
        result = delegate_tool._run_single_child(0, "private synthetic goal", child, parent(), correlation_id="corr-1")
    assert result["status"] == "completed"
    assert policy.requests == [{"subagent_id": "opaque-child-id", "task_index": 0, "correlation_id": "corr-1"}]
    assert policy.exits == [True]


class ShortPlan(PlannedPolicy):
    def plan(self, _parent, descriptors):
        return ("plan-0",)


def test_delegate_task_refuses_a_batch_the_plan_does_not_cover():
    import json
    owner = parent()
    owner._delegate_depth = 0
    with bind_subagent_execution_policy(ShortPlan()):
        out = json.loads(delegate_tool.delegate_task(tasks=[{"goal": "summarize the first synthetic file"}, {"goal": "summarize the second synthetic file"}], parent_agent=owner))
        managed = json.loads(delegate_tool.delegate_task(
            goal="summarize the first synthetic file", parent_agent=owner, credentials_cfg={"provider": "x"}))
    assert "does not cover" in out["error"], out
    assert "host route" in managed["error"], managed
    assert owner._active_children == []


class _Pool:
    def __init__(self):
        self.released = []

    def release_lease(self, lease_id):
        self.released.append(lease_id)


def test_setup_failure_releases_resources_before_the_permit_settles(monkeypatch):
    """codex r6 P1-1: a setup error after the credential lease still runs the full teardown first."""
    child = Child()
    policy = ExitPolicy(child=child)
    pool, seen_at_finish = _Pool(), []
    owner = parent()
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (pool, "lease-1"))

    def broken_register(*_a, **_k):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(delegate_tool, "_register_child", broken_register)
    original_finish = policy.finish_exit

    def finish_exit(receipt):
        seen_at_finish.append((list(pool.released), child.closed.is_set()))
        original_finish(receipt)

    policy.finish_exit = finish_exit
    with bind_subagent_execution_policy(policy):
        result = run(child, owner)
    assert result["status"] == "error" and child.calls == 0, result
    assert seen_at_finish == [(["lease-1"], True)]
    assert [(r.started, r.usage_status) for r in policy.receipts] == [(False, "not_started")]


def test_worker_fence_refusal_keeps_an_automatic_resume_claim(monkeypatch):
    """codex r6 P1-2: no run record before the fence; the claim goes back and the result stays silent."""
    import tools.delegate_tool_resumable as resumable
    child = Child()
    child._delegate_run_origin = "auto"
    policy = ExitPolicy(child=child, recheck_error=RuntimeError("revoked at worker boundary"))
    starts, hand_backs = [], []
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    monkeypatch.setattr(resumable, "record_start", lambda run: starts.append(run))
    monkeypatch.setattr(resumable, "release_unstarted", lambda c: hand_backs.append(c) or True)
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert child.calls == 0 and starts == []
    assert hand_backs and all(c is child for c in hand_backs)
    assert result.get("unstarted_auto") is True and result["error_code"] == "execution_not_admitted", result


def test_run_record_is_written_by_the_worker_after_the_fence(monkeypatch):
    import tools.delegate_tool_resumable as resumable
    child, policy = Child(), Policy()
    starts = []
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    monkeypatch.setattr(resumable, "record_start", lambda run: starts.append(threading.current_thread()))
    with bind_subagent_execution_policy(policy):
        assert run(child, parent())["status"] == "completed"
    assert len(starts) == 1 and starts[0] is not threading.main_thread()


def test_schema_repair_runs_inside_the_fenced_worker(monkeypatch):
    """codex r6 P1-4: both turns run on the one worker thread under one permit."""
    child, policy = Child(("not valid JSON", '{"ok": true}')), Policy()
    child._delegate_output_schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    threads = []
    original_conversation = child.run_conversation

    def record_thread(**kwargs):
        threads.append(threading.current_thread())
        return original_conversation(**kwargs)

    child.run_conversation = record_thread
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["schema_valid"] is True and child.calls == 2
    assert len(threads) == 2 and threads[0] is threads[1] and threads[0] is not threading.current_thread()
    assert policy.exits == [True]


def test_a_unit_queued_before_submit_failed_runs_once(monkeypatch):
    """codex r6 P1-3: whichever of the queued worker and the synchronous fallback claims the unit runs it."""
    from tools import async_delegation, delegate_tool_dispatch as dispatch
    runs, captured = [], {}
    unit = SimpleNamespace(children=[(0, {"goal": "g"}, Child())], task_list=[{"goal": "g"}], context=None,
                           top_role="leaf", creds={"model": None}, live_writers=[])
    monkeypatch.setattr(dispatch, "_execute_and_aggregate", lambda u, **_k: runs.append(u) or {"results": ["ran"]})

    def queued_then_raised(**kwargs):
        captured["runner"] = kwargs["runner"]
        return {"status": "rejected", "error": "Failed to schedule async delegation batch: boom"}

    monkeypatch.setattr(async_delegation, "dispatch_async_delegation_batch", queued_then_raised)
    # The fallback claims first: the late worker runs nothing.
    out = dispatch._dispatch_unit(unit, "u-1", None, {})
    assert out["_unit_claim"].acquire(blocking=False)
    assert captured["runner"]() == {"results": [], "total_duration_seconds": 0.0} and runs == []
    # The worker claims first: the fallback must not take the unit.
    out = dispatch._dispatch_unit(unit, "u-2", None, {})
    assert captured["runner"]() == {"results": ["ran"]} and len(runs) == 1
    assert not out["_unit_claim"].acquire(blocking=False)
    entries = dispatch._claimed_elsewhere(unit)
    assert [e["status"] for e in entries] == ["error"] and runs == [unit]


def test_startup_machine_fence_record_and_conversation_are_one_sequence():
    """Batch and lifecycle views are projections of one machine, not three flags."""
    from agent.subagent_execution import StartPhase, SubagentStartup, not_started_result

    startup = SubagentStartup()
    seen = []
    startup.add_listener(lambda: seen.append((startup.phase, startup.public_state(), startup.started)))
    assert startup.public_state() == "PENDING" and startup.started is False

    startup.enter_runner()  # lifecycle entry
    startup.enter_runner()  # batch entry, same object
    assert startup.phase is StartPhase.RUNNER
    assert startup.public_state() == "RUNNING" and startup.started is False
    assert seen == [(StartPhase.RUNNER, "RUNNING", False)]

    assert startup.begin_worker() is True
    assert startup.phase is StartPhase.FENCED and startup.started is False
    assert startup.public_state() == "RUNNING"
    assert startup.begin_worker() is False  # a second fence call does not unset the first
    assert startup.started is False and startup.not_started is False

    writes = []
    assert startup.record_durable(lambda: writes.append("row")) is True
    assert writes == ["row"] and startup.phase is StartPhase.RECORDED
    assert startup.record_durable(lambda: writes.append("again")) is False and writes == ["row"]
    assert startup.begin_conversation() is True and startup.phase is StartPhase.CONVERSING
    assert startup.started is True and startup.public_state() == "RUNNING"
    assert startup.not_started_result() == not_started_result()


def test_startup_machine_refuses_before_the_fence_and_blocks_a_closed_start():
    from agent.subagent_execution import StartPhase, SubagentStartup

    closed = SubagentStartup()
    closed.enter_runner()
    assert closed.close_start() is False
    assert closed.begin_worker() is False
    assert closed.started is False and closed.not_started is True
    assert closed.public_state() == "STARTING" and closed.phase is StartPhase.NOT_STARTED
    assert closed.record_durable(lambda: (_ for _ in ()).throw(AssertionError("wrote before the fence"))) is False

    refused = SubagentStartup()
    refused.enter_runner()
    refused.admit()
    refused.refuse()
    assert refused.phase is StartPhase.REFUSED
    assert refused.public_state() == "STARTING" and refused.started is False
    rechecked = []
    assert refused.begin_worker(lambda: rechecked.append(True) or True) is False
    assert rechecked == []
    assert refused.phase is StartPhase.REFUSED
    assert refused.started is False and refused.not_started is True
    assert refused.public_state() == "STARTING"


def test_startup_recheck_false_refuses_and_an_exception_refuses():
    """A host recheck that returns False refuses the fence. None still passes. An exception refuses."""
    from agent.subagent_execution import StartPhase, SubagentStartup

    refused = SubagentStartup()
    refused.enter_runner()
    exits = []
    assert refused.begin_worker(lambda: False, on_unstarted_exit=lambda: exits.append("exit")) is False
    assert exits == ["exit"]
    assert refused.started is False and refused.not_started is True
    assert refused.phase is StartPhase.NOT_STARTED and refused.public_state() == "STARTING"
    assert refused.begin_worker() is False

    passed = SubagentStartup()
    passed.enter_runner()
    assert passed.begin_worker(lambda: None) is True
    assert passed.started is False and passed.phase is StartPhase.FENCED

    refused = SubagentStartup()
    refused.enter_runner()
    exits = []

    def boom():
        raise RuntimeError("revoked at worker boundary")

    try:
        refused.begin_worker(boom, on_unstarted_exit=lambda: exits.append("exit"))
    except RuntimeError as exc:
        assert str(exc) == "revoked at worker boundary"
    else:
        raise AssertionError("the recheck exception must propagate")
    assert exits == ["exit"]
    assert refused.started is False and refused.not_started is True
    assert refused.public_state() == "STARTING" and refused.phase is StartPhase.NOT_STARTED


def test_recheck_exception_not_started_rejects_a_second_begin_worker():
    """A host recheck that raises leaves NOT_STARTED with the start gate closed.

    worker_exited clears the in-flight flag. A later SubagentExecution.begin_worker must
    fail closed and must not consult the host recheck again, even when that recheck would
    now pass.
    """
    from agent.subagent_execution import StartPhase, SubagentExecution

    calls = []

    class Permit:
        def begin_worker(self):
            calls.append("recheck")
            if len(calls) == 1:
                raise RuntimeError("revoked at worker boundary")
            return None

        def finish(self, *, started):
            calls.append(("finish", started))

    execution = SubagentExecution(permit=Permit())
    execution.startup.enter_runner()
    try:
        execution.begin_worker()
    except RuntimeError as exc:
        assert str(exc) == "revoked at worker boundary"
    else:
        raise AssertionError("the recheck exception must propagate")

    assert calls == ["recheck"]
    assert execution.startup.phase is StartPhase.NOT_STARTED
    assert execution.startup.started is False and execution.startup.not_started is True
    assert execution.startup.public_state() == "STARTING"
    assert execution.begin_worker() is False
    assert execution.startup.begin_worker() is False
    assert calls == ["recheck"]
    assert execution.startup.phase is StartPhase.NOT_STARTED
    assert execution.startup.started is False and execution.startup.not_started is True
    assert execution.startup.public_state() == "STARTING"


def test_refuse_during_recheck_stays_refused_and_does_not_pass():
    """A refuse() that lands while the host recheck runs is confirmed under the same lock.

    The fence must not pass, REFUSED must stay REFUSED, and the two bits must not both be true.
    """
    from agent.subagent_execution import StartPhase, SubagentStartup

    startup = SubagentStartup()
    startup.enter_runner()
    startup.admit()
    exits = []

    def recheck():
        startup.refuse()
        return True

    assert startup.begin_worker(recheck, on_unstarted_exit=lambda: exits.append("exit")) is False
    assert exits == ["exit"]
    assert startup.phase is StartPhase.REFUSED
    assert startup.started is False and startup.not_started is True
    assert startup.public_state() == "STARTING"


def test_startup_parent_stop_after_the_record_is_not_started():
    """A stop after the record and before the conversation does not set the receipt bit."""
    from agent.subagent_execution import StartPhase, SubagentStartup

    startup = SubagentStartup()
    startup.enter_runner()
    assert startup.begin_worker() is True
    assert startup.started is False
    assert startup.record_durable(lambda: None) is True
    assert startup.started is False
    payload = startup.decline_conversation()
    assert payload["_not_started"] is True and payload["api_calls"] == 0
    assert startup.started is False and startup.not_started is True
    assert startup.phase is StartPhase.NOT_STARTED
    assert startup.public_state() == "STARTING"


def test_startup_durable_write_closed_during_the_write_fails_closed():
    """Closing the fence inside the write does not leave a recorded start or begin the conversation."""
    from agent.subagent_execution import StartPhase, SubagentStartup

    startup = SubagentStartup()
    startup.enter_runner()
    assert startup.begin_worker() is True
    rolled = []

    def close_during_write():
        assert startup.close_start() is True

    assert startup.record_durable(close_during_write, on_abandon=lambda: rolled.append("abandon")) is False
    assert rolled == ["abandon"]
    assert startup.phase is StartPhase.NOT_STARTED and startup.durable_written is False
    assert startup.started is False
    assert startup.begin_conversation() is False
    assert startup.begin_worker() is False


def test_durable_written_stays_false_when_the_write_callback_raises():
    """The phase records that a write was invoked. The flag records that the callback returned."""
    from agent.subagent_execution import StartPhase, SubagentStartup

    startup = SubagentStartup()
    startup.enter_runner()
    assert startup.begin_worker() is True

    def boom():
        raise RuntimeError("record failed")

    try:
        startup.record_durable(boom)
    except RuntimeError as exc:
        assert str(exc) == "record failed"
    else:
        raise AssertionError("the write exception must propagate")
    assert startup.phase is StartPhase.RECORDED
    assert startup.durable_written is False
    assert startup.started is False
    assert startup.record_durable(lambda: (_ for _ in ()).throw(AssertionError("wrote twice"))) is False


def test_startup_claim_hand_back_and_exit_handoff_have_one_owner():
    from agent import subagent_execution as sx

    handed = []
    original = sx.release_unstarted_claim
    sx.release_unstarted_claim = lambda child: handed.append(child) or True
    try:
        startup = sx.SubagentStartup()
        startup.enter_runner()
        startup.refuse()
        child = object()
        assert startup.release_claim(child) is True
        assert handed == [child]
    finally:
        sx.release_unstarted_claim = original

    execution = sx.SubagentExecution()
    ran = []
    assert execution.begin_worker() is True
    execution.controller_exited(lambda: ran.append("later"))
    assert ran == []
    execution.worker_exited()
    assert ran == ["later"]
    execution.controller_exited(lambda: ran.append("again"))
    assert ran == ["later"]

    immediate = sx.SubagentExecution()
    immediate.controller_exited(lambda: ran.append("now"))
    assert ran == ["later", "now"]


def test_lifecycle_and_batch_drive_one_startup_machine(monkeypatch):
    """The lifecycle runner binds a machine; the batch runner enters that same object and then fences it."""
    from agent.subagent_execution import SubagentStartup
    calls = []
    original = SubagentStartup.enter_runner

    def spy(self):
        calls.append(self)
        return original(self)

    monkeypatch.setattr(SubagentStartup, "enter_runner", spy)
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    monkeypatch.setattr(delegate_tool, "_build_child_preserving_parent_tools", lambda **_kwargs: Child())
    monkeypatch.setattr("tools.delegate_tool_config._resolve_delegation_credentials", lambda *_args: {
        "provider": "fixture", "model": "fixture-model", "base_url": None, "api_key": None, "api_mode": None,
    })

    assert run(Child(), parent())["status"] == "completed"
    batch_machines = list(calls)
    assert len(batch_machines) == 1

    service = SubagentLifecycleService(lambda: parent())
    handle = service.launch(SubagentLaunchRequest(goal="private synthetic review"))
    assert service.wait(handle, timeout_seconds=5).state is SubagentState.SUCCEEDED
    lifecycle_machines = calls[len(batch_machines):]
    # lifecycle _run, the lifecycle bridge, and _run_single_child all enter the one machine.
    # Hold the objects and compare with ``is``: ``id()`` can be reused after the batch machine is collected.
    assert len(lifecycle_machines) >= 2 and all(machine is lifecycle_machines[0] for machine in lifecycle_machines)
    assert all(machine is not lifecycle_machines[0] for machine in batch_machines)


def test_lifecycle_conversation_batch_starts_and_settles_each_layer_once(monkeypatch):
    """A lifecycle child that batch-delegates during its conversation starts both layers.

    Each layer's cleanup and its permit settlement run once. The startup handoff is gone
    before the worker copies the context, so the inner batch does not reuse the outer fence
    or the outer controller callback.
    """
    from agent.subagent_execution import active_subagent_startup
    from tools.delegate_tool_dispatch import _Batch, _execute_and_aggregate

    class CountingChild(Child):
        def __init__(self, subagent_id):
            super().__init__()
            self._subagent_id = subagent_id
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            super().close()

    class LayerPermit:
        def __init__(self, sink, subagent_id):
            self._sink = sink
            self._subagent_id = subagent_id

        def finish(self, *, started):
            self._sink.append((self._subagent_id, started))

    class LayerPolicy:
        def __init__(self):
            self.settlements = []

        def acquire(self, request, _cancelled):
            return LayerPermit(self.settlements, request.subagent_id)

    outer = CountingChild("lifecycle-child")
    outer._active_children = []
    outer._active_children_lock = threading.Lock()
    outer._interrupt_requested = False

    def converse(**_kwargs):
        assert active_subagent_startup.get() is None
        outer.calls += 1
        inners = [CountingChild("batch-0"), CountingChild("batch-1")]
        outer.inners = inners
        goals = ("summarize the first synthetic file", "summarize the second synthetic file")
        batch = _Batch(
            [{"goal": goal} for goal in goals],
            [(index, {"goal": goal}, child) for index, (goal, child) in enumerate(zip(goals, inners))],
            outer, {"model": None}, None, "leaf", 2, None, [], [],
            "", "", None, None, False, 0.0,
        )
        outer.batch = _execute_and_aggregate(batch)
        return {"final_response": "finished", "completed": True, "api_calls": 1, "messages": []}

    outer.run_conversation = converse
    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    monkeypatch.setattr(delegate_tool, "_build_child_preserving_parent_tools", lambda **_kwargs: outer)
    monkeypatch.setattr("tools.delegate_tool_config._resolve_delegation_credentials", lambda *_args: {
        "provider": "fixture", "model": "fixture-model", "base_url": None, "api_key": None, "api_mode": None,
    })
    policy = LayerPolicy()
    service = SubagentLifecycleService(lambda: parent())
    with bind_subagent_execution_policy(policy):
        handle = service.launch(SubagentLaunchRequest(goal="private synthetic review"))
        assert service.wait(handle, timeout_seconds=5).state is SubagentState.SUCCEEDED
    assert outer.calls == 1
    assert [child.calls for child in outer.inners] == [1, 1]
    assert outer.close_calls == 1
    assert [child.close_calls for child in outer.inners] == [1, 1]
    assert sorted(policy.settlements) == [("batch-0", True), ("batch-1", True), ("lifecycle-child", True)]
    assert [entry["status"] for entry in outer.batch["results"]] == ["completed", "completed"]


def test_dispatch_unstarted_release_uses_the_startup_claim(monkeypatch):
    from agent import subagent_execution as sx
    from tools import delegate_tool_dispatch as dispatch

    handed = []
    monkeypatch.setattr(sx, "release_unstarted_claim", lambda child: handed.append(child) or True)
    child = Child()
    dispatch._release_unstarted_child(SimpleNamespace(parent_agent=parent()), child)
    assert handed == [child] and child.closed.is_set()


def test_host_recheck_false_refuses_the_worker_like_an_exception():
    """codex r7 P1: SubagentExecution.begin_worker passes the host hook's return value through.

    False refuses the start. None still passes, and the receipt bit stays clear until the
    conversation. A second begin_worker does not consult the hook again.
    """
    from agent.subagent_execution import StartPhase, SubagentExecution

    calls = []

    class Refuse:
        def begin_worker(self):
            calls.append("recheck")
            return False

        def finish(self, *, started):
            calls.append(("finish", started))

    execution = SubagentExecution(permit=Refuse())
    execution.startup.enter_runner()
    assert execution.begin_worker() is False
    assert calls == ["recheck"]
    assert execution.startup.phase is StartPhase.NOT_STARTED
    assert execution.startup.started is False and execution.startup.not_started is True
    assert execution.begin_worker() is False
    assert calls == ["recheck"]

    class AllowNone:
        def begin_worker(self):
            return None

    allowed = SubagentExecution(permit=AllowNone())
    allowed.startup.enter_runner()
    assert allowed.begin_worker() is True
    assert allowed.startup.phase is StartPhase.FENCED
    assert allowed.startup.started is False


def test_record_write_timeout_fails_closed_and_rolls_the_record_back(monkeypatch):
    """codex r7 P1: a timeout or cancel during record_start does not start the conversation.

    The start gate stays closed, the committed row is rolled back, and the permit settles
    unstarted. The conversation call never runs.
    """
    import tools.delegate_tool_resumable as resumable

    child = Child()
    child._delegate_run_origin = "auto"
    child._delegate_claim = ("db", "opaque-child-id", "resumable")
    policy = ExitPolicy(child=child)
    rolled = []

    def record_start(run):
        run.child._delegate_durable = {"pending": None, "committed": True, "db": "db", "stopped": False}
        assert run.execution.startup.close_start() is True

    def abandon(run):
        rolled.append(run.child)
        run.child._delegate_durable = None

    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    monkeypatch.setattr(resumable, "record_start", record_start)
    monkeypatch.setattr(resumable, "abandon_inconsistent_start", abandon)
    monkeypatch.setattr(resumable, "release_unstarted", lambda c: True)
    monkeypatch.setattr(resumable, "record_stop", lambda *args, **kwargs: None)
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert child.calls == 0
    assert rolled == [child]
    assert child._delegate_durable is None
    assert result.get("status") != "completed"
    assert [(r.started, r.usage_status) for r in policy.receipts] == [(False, "not_started")]


def test_submit_failure_keeps_a_worker_owned_dispatch_and_deletes_before_the_lease(monkeypatch):
    """codex r7 P1: submit() raising after the worker took the claim must not drop its result.

    Ownership is decided before either record is deleted. A worker that owns the unit keeps
    the in-memory record so finalize can deliver. A worker that does not own it loses the
    in-memory record and the durable dispatch row before the approval lease is released.
    """
    import tools.async_delegation as ad
    from hermes_cli import backend_retirement

    events = []

    class Lease:
        def release(self):
            events.append("lease")

    class Ret:
        def acquire(self):
            return True

        def release(self):
            events.append("retire-release")

    monkeypatch.setattr(ad, "worker_ledger", lambda: None)
    monkeypatch.setattr(ad, "_persist_dispatch", lambda record: events.append(("persist", record["delegation_id"])))
    monkeypatch.setattr(ad, "_delete_unscheduled_dispatch", lambda delegation_id: events.append(("delete", delegation_id)))
    monkeypatch.setattr(ad, "_finalize", lambda delegation_id, result, status: events.append(
        ("finalize", delegation_id, ad._records.get(delegation_id) is not None)))
    monkeypatch.setattr("tools.approval_notify_lease.acquire", lambda key: Lease())
    monkeypatch.setattr("tools.approval_notify_lease.run", lambda lease, fn: fn())
    monkeypatch.setattr(backend_retirement, "retirement", Ret())

    owned_claim = threading.Lock()

    def owned_runner():
        assert ad.claim_dispatch_worker("unit-owned", owned_claim) is True
        return {"results": [{"status": "completed"}], "total_duration_seconds": 0.0}

    class RunThenRaise:
        def submit(self, fn):
            fn()
            raise RuntimeError("queued then submit failed")

    class RaiseBeforeWorker:
        def submit(self, fn):
            raise RuntimeError("submit failed before the worker")

    def dispatch(delegation_id, runner, executor):
        monkeypatch.setattr(ad, "_get_executor", lambda _n: executor)
        ad._records.pop(delegation_id, None)
        ad._submit_abandoned.discard(delegation_id)
        return ad._dispatch_admitted(
            delegation_id=delegation_id, goal="g", goals=["g"], context=None, toolsets=None,
            role="leaf", model=None, session_key="fixture-session", parent_session_id=None,
            runner=runner, origin_ui_session_id="", origin_session_id="", interrupt_fn=None,
            max_async_children=8, progress_fn=None, capacity_error="full",
        )

    try:
        owned = dispatch("unit-owned", owned_runner, RunThenRaise())
        assert owned["status"] == "dispatched" and owned["delegation_id"] == "unit-owned"
        assert ("finalize", "unit-owned", True) in events
        assert not any(event[0] == "delete" for event in events if isinstance(event, tuple))
        assert "lease" not in events
        assert not owned_claim.acquire(blocking=False)

        events.clear()
        lost = dispatch("unit-lost", lambda: {"results": []}, RaiseBeforeWorker())
        assert lost["status"] == "rejected"
        assert events.index(("delete", "unit-lost")) < events.index("lease")
        assert "unit-lost" not in ad._records
        lost_claim = threading.Lock()
        assert ad.claim_dispatch_worker("unit-lost", lost_claim) is False
        assert lost_claim.acquire(blocking=False)
    finally:
        for delegation_id in ("unit-owned", "unit-lost"):
            ad._records.pop(delegation_id, None)
            ad._submit_abandoned.discard(delegation_id)


def test_conversation_not_entered_is_not_settled_as_started(monkeypatch):
    """codex r7 P1: the receipt bit flips only when the conversation call is entered.

    A parent stop after the run record and before that call settles unstarted, so option B
    does not charge the reservation.
    """
    import tools.delegate_tool_resumable as resumable

    child = Child()
    policy = ExitPolicy(child=child)

    def record_start(run):
        assert run.execution.startup.started is False
        assert run.execution.startup.phase.name == "RECORDED"
        run.child._delegate_auto_cancelled = "parent stopped before the conversation"

    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    monkeypatch.setattr(resumable, "record_start", record_start)
    monkeypatch.setattr(resumable, "release_unstarted", lambda c: True)
    monkeypatch.setattr(resumable, "record_stop", lambda *args, **kwargs: None)
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert child.calls == 0
    assert result["status"] == "interrupted", result
    assert [(r.started, r.usage_status) for r in policy.receipts] == [(False, "not_started")]


def test_auto_setup_error_before_record_start_carries_unstarted_auto(monkeypatch):
    """codex r7 P2: a setup error before record_start hands the claim back and stays silent.

    The error entry carries ``unstarted_auto`` so the parent is not also told about a failure
    the next attempt, or its give-up, will report.
    """
    import tools.delegate_tool_resumable as resumable

    child = Child()
    child._delegate_run_origin = "auto"
    policy = ExitPolicy(child=child)
    handed = []

    def broken_register(*_args, **_kwargs):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(delegate_tool, "_lease_child_credential", lambda _child: (None, None))
    monkeypatch.setattr(delegate_tool, "_register_child", broken_register)
    monkeypatch.setattr(resumable, "release_unstarted", lambda c: handed.append(c) or True)
    with bind_subagent_execution_policy(policy):
        result = run(child, parent())
    assert result["status"] == "error" and result.get("unstarted_auto") is True, result
    assert handed == [child]
    assert child.calls == 0
    assert [(r.started, r.usage_status) for r in policy.receipts] == [(False, "not_started")]
