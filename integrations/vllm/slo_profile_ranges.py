"""Opt-in NVTX + CUDA-event instrumentation. Disabled returns original functions.
Nested ranges are inclusive and MUST NOT be added together as a latency decomposition.
Event flushing synchronizes; profiling runs are excluded from benchmark comparisons.
"""

import atexit, functools, json, os, time

ENABLED = os.environ.get("SLO_COMPONENT_PROFILE") == "1"
MODE = os.environ.get("SLO_PROFILE_MODE", "events")
_pending = []
_depth = 0


def flush():
    if not _pending:
        return
    import torch

    torch.cuda.synchronize()
    rows = []
    for name, start, end, cpu_ms in _pending:
        rows.append(
            dict(
                name=name,
                gpu_elapsed_ms=start.elapsed_time(end),
                cpu_elapsed_ms=cpu_ms,
                inclusive=True,
            )
        )
    path = os.environ.get("SLO_PROFILE_EVENTS")
    if path:
        with open(path + "." + str(os.getpid()) + ".jsonl", "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    _pending.clear()


if ENABLED:
    atexit.register(flush)


_cpu_rows = []


def cpu_flush():
    if not _cpu_rows:
        return
    path = os.environ.get("SLO_PROFILE_EVENTS")
    if path:
        with open(path + ".cpu." + str(os.getpid()) + ".jsonl", "a") as f:
            for row in _cpu_rows:
                f.write(json.dumps(row) + "\n")
    _cpu_rows.clear()


if MODE == "cpu":
    atexit.register(cpu_flush)


def cpu_profile(fn, label):
    if label in ("tree.kv_commit_kernel",):
        return fn

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        global _depth
        active = os.path.exists(
            "/tmp/"
            + os.path.basename(os.environ.get("SLO_PROFILE_EVENTS", ""))
            + ".active"
        )
        if not active:
            return fn(*args, **kwargs)
        t = time.perf_counter()
        _depth += 1
        try:
            return fn(*args, **kwargs)
        finally:
            _cpu_rows.append(dict(name=label, cpu_ms=(time.perf_counter() - t) * 1000))
            _depth -= 1
            if _depth == 0 and len(_cpu_rows) >= 128:
                cpu_flush()

    return wrapped


def profile(label, gpu=True):
    def decorate(fn):
        if not ENABLED:
            return fn
        if MODE == "cpu":
            return cpu_profile(fn, label)

        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            global _depth
            import torch

            name = label
            if label == "runner.step" and len(args) > 1:
                scheduled = getattr(args[1], "num_scheduled_tokens", {})
                if isinstance(scheduled, dict):
                    name += f" reqs={len(scheduled)} tokens={sum(scheduled.values())}"
            active_path = (
                "/tmp/"
                + os.path.basename(os.environ.get("SLO_PROFILE_EVENTS", ""))
                + ".active"
            )
            active = os.path.exists(active_path)
            if active:
                name = "measured/" + name
            use_events = (
                MODE == "events"
                and gpu
                and active
                and torch.cuda.is_initialized()
                and not torch.cuda.is_current_stream_capturing()
            )
            start = end = None
            if use_events:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
            begin = time.perf_counter()
            _depth += 1
            torch.cuda.nvtx.range_push(name)
            try:
                if MODE == "events":
                    with torch.profiler.record_function(name):
                        return fn(*args, **kwargs)
                return fn(*args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()
                cpu_ms = (time.perf_counter() - begin) * 1000
                _depth -= 1
                if use_events:
                    end.record()
                    _pending.append((name, start, end, cpu_ms))
                if _depth == 0 and len(_pending) >= 512:
                    flush()

        return wrapped

    return decorate
