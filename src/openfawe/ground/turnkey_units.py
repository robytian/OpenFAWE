"""Several turnkey units flown side by side in lockstep (OF-0011 revision 6 addendum 90 and its revision 1, F4c).

Each unit runs in a child process of its own (a fresh interpreter, ``spawn``), so the controller library's and
HydroDyn's module state are one per unit, the units compute in parallel, and nothing is shared but what the coordinator
passes. The parent is the coordinator: every unit stops once per period at its synchronisation point and sends
``(k, payload)``; when every unit still flying has sent period ``k``, the coordinator calls ``coupling(k, payloads)``
(a dict unit -> payload) and sends each unit its answer (``None`` without a coupling). A unit that has ended sends its
final summary and leaves; the others go on alone.

A unit is described by a **builder**: ``"PATH.py:function"`` (a file below the repository, imported in the child by its
path) and keyword arguments (picklable). The builder is called in the child as ``builder(sync, **kwargs)`` where
``sync(k, payload)`` is the synchronisation (it returns the coordinator's answer); the builder flies the unit, calling
``sync`` once per period at the point it chooses (after the period's record when nothing is coupled; in the floating
base's ``period_end`` for a shared mooring; before the period's loads for a wake exchange), and returns a JSON-able
summary.

This module does nothing unless asked: no other module imports it.
"""
from __future__ import annotations

import importlib.util
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path


def _load(builder):
    path, _, name = builder.rpartition(":")
    if not path or not name:
        raise ValueError(f"a builder is 'PATH.py:function', got {builder!r}")
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"unit_builder_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def _child(conn, builder, kwargs):
    """The unit's process: run the builder with a ``sync`` that talks to the coordinator."""
    state = dict(k=None)

    def sync(k, payload=None):
        if state["k"] is not None and k != state["k"] + 1:
            raise RuntimeError(f"sync periods must follow one another: {state['k']} then {k}")
        state["k"] = k
        conn.send(("period", k, payload))
        kind, answer = conn.recv()
        if kind != "answer":
            raise RuntimeError(f"coordinator sent {kind!r}")
        return answer
    try:
        summary = _load(builder)(sync, **kwargs)
        conn.send(("done", state["k"], summary))
    except BaseException as error:           # noqa: BLE001 - reported to the coordinator, which ends the run
        conn.send(("error", state["k"], dict(type=type(error).__name__, text=str(error),
                                             traceback=traceback.format_exc()[-4000:])))
    finally:
        conn.close()


def run_units(units, coupling=None):
    """Fly ``units`` (a dict name -> (builder, kwargs)) in lockstep. Returns dict(units=name -> dict(status 'done' |
    'error', last_period, summary or error, wall_s), periods, wall_s, coupling_calls).

    A unit's error does not stop the others: it leaves the lockstep (its partners' later periods go on without it) and
    its row says what happened. ``coupling(k, payloads)`` returns a dict name -> answer for the units in ``payloads``."""
    ctx = mp.get_context("spawn")
    started = time.time()
    procs, conns, rows = {}, {}, {}
    for name, (builder, kwargs) in units.items():
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_child, args=(child, builder, dict(kwargs)), name=f"unit-{name}")
        proc.start()
        child.close()
        procs[name], conns[name] = proc, parent
        rows[name] = dict(status="running", started=time.time())
    calls, k_now = 0, None
    active = set(units)
    while active:
        waiting = {}
        for name in sorted(active):
            try:
                message = conns[name].recv()
            except EOFError:                     # the process died without a word (a crash in native code)
                procs[name].join(timeout=60)
                message = ("error", None, dict(type="EOFError", text=f"unit process ended, exit code {procs[name].exitcode}"))
            kind = message[0]
            if kind == "period":
                _, k, payload = message
                waiting[name] = (k, payload)
            else:
                _, last, info = message
                rows[name].update(status="done" if kind == "done" else "error", last_period=last,
                                  wall_s=time.time() - rows[name].pop("started"),
                                  **({"summary": info} if kind == "done" else {"error": info}))
                active.discard(name)
        if not waiting:
            continue
        ks = {k for k, _ in waiting.values()}
        if len(ks) != 1:
            raise RuntimeError(f"units out of step: {sorted(ks)}")
        k_now = ks.pop()
        payloads = {name: payload for name, (_, payload) in waiting.items()}
        answers = coupling(k_now, payloads) if coupling is not None else {}
        calls += coupling is not None
        for name in waiting:
            conns[name].send(("answer", (answers or {}).get(name)))
    for name, proc in procs.items():
        proc.join(timeout=60)
        rows[name]["exit_code"] = proc.exitcode
        conns[name].close()
    return dict(units=rows, periods=None if k_now is None else k_now + 1, wall_s=time.time() - started,
                coupling_calls=calls)
