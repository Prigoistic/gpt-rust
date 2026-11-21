"""Emit real host-commit events from the two measured Python 3.12 stream probes."""
import argparse
import json
import sys
from types import CodeType
from pathlib import Path

def emit(**event):
    print("BLT_EVENT " + json.dumps(event, separators=(",", ":")), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--prompt", choices=["all", "prose", "code", "hindi"], default="all")
    args = parser.parse_args()
    sys.path.insert(0, str(args.probes.resolve()))
    import stream_probe
    import visible_first
    from blt_baseline.native import NativeBLT
    from blt_baseline.evidence import Config

    emit(kind="status", message="Loading checkpoint")
    model = NativeBLT(Config.load(args.config.resolve()))
    for key, prompt in stream_probe.PROMPTS.items():
        if args.prompt not in ("all", key):
            continue
        gold = model.generate([prompt], 40)["ids"][0]
        for lane, probe, width in [("ar", stream_probe, 1), ("block", stream_probe, 4), ("visible", visible_first, 4)]:
            emit(kind="status", message="Warming policy", prompt=key, lane=lane)
            probe.run(model, prompt, width, 40)
            fn = probe.run.__wrapped__
            code = next(c for c in fn.__code__.co_consts if isinstance(c, CodeType) and c.co_name == "commit")
            monitor = sys.monitoring
            tool = 4
            monitor.use_tool_id(tool, "blt-commit-viewer")
            events = []
            def observe(_code, _offset, _value):
                frame = sys._getframe(1)
                local = frame.f_locals
                outer = frame.f_back.f_locals
                symbols = local["symbols"]
                is_block = outer.get("committed") is symbols
                e = dict(kind="commit", prompt=key, lane=lane, ms=local["now"]*1000,
                         ids=list(symbols), proposed=list(outer["proposed"]) if is_block else [],
                         accepted=outer["accepted"] if is_block else 0)
                events.extend(symbols)
                emit(**e)
            emit(kind="start", prompt=key, lane=lane, text=prompt)
            try:
                monitor.register_callback(tool, monitor.events.PY_RETURN, observe)
                monitor.set_local_events(tool, code, monitor.events.PY_RETURN)
                row = probe.run(model, prompt, width, 40)
            finally:
                monitor.set_local_events(tool, code, 0)
                monitor.register_callback(tool, monitor.events.PY_RETURN, None)
                monitor.free_tool_id(tool)
            if events != gold or row["ids"] != gold:
                raise RuntimeError("capture does not match the reference output")
            emit(kind="end", prompt=key, lane=lane, ms=row["seconds"]*1000)
    emit(kind="done")
if __name__ == "__main__":
    main()
