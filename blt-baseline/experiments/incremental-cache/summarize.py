"""Validate the two raw JSONL records and recompute latency and patch stability."""
import json
from pathlib import Path
from statistics import median

def read(name):
    return list(map(json.loads, Path(__file__).with_name(name).read_text().splitlines()))

def main():
    observations = read("entropy.jsonl")
    assert observations[-1] == {"kind":"done"}
    parity = [r for r in observations if r["kind"] == "parity"]
    assert [r["start"] for r in parity] == [31,510,8190]
    rows = [r for r in observations if r["kind"] == "request"]
    assert len(rows) == 36
    summaries = {}
    for prompt in ("prose","code","long"):
        group = [r for r in rows if r["prompt"] == prompt]
        assert len(group)==12 and all(r["ids"]==group[0]["ids"] for r in group)
        samples = {}
        for mode in ("reference","incremental"):
            ordered = sorted((r for r in group if r["mode"]==mode), key=lambda r:r["rep"])
            assert [r["rep"] for r in ordered]==list(range(6))
            samples[mode] = [r["seconds"] for r in ordered if not r["warmup"]]
        summaries[prompt] = dict(prompt_bytes=group[0]["bytes"],
                                 reference_seconds=median(samples["reference"]),
                                 incremental_seconds=median(samples["incremental"]),
                                 paired_speedup=median(a/b for a,b in zip(samples["reference"],samples["incremental"])),
                                 fallback_rows=sum(r["fallback"] for r in group))
    events = read("patch-state.jsonl")
    assert len(events)==54
    state = {}
    for kind, expected in (("append",48),("replace_draft",6)):
        selection=[r for r in events if r["event"]==kind]
        assert len(selection)==expected
        state[kind] = dict(transitions=len(selection),closed_rows=sum(r["structurally_closed"] for r in selection),
                           changed_rows=sum(r["changed_closed"] for r in selection),
                           affected_transitions=sum(r["changed_closed"]>0 for r in selection),
                           max_delta=max(r["max_closed_input_delta"] for r in selection),
                           equal_markers=all(r["same_document_markers"] for r in selection))
    replay = read("patch-input-reuse.jsonl")
    assert len(replay) == len(events)
    for previous, repeat in zip(events,replay):
        assert all(repeat[k] == v for k,v in previous.items())
    sensitive = [r for r in replay if r["changed_closed"]]
    reuse = dict(interventions=len(sensitive), greedy_flips=sum(r["reference_id"] != r["reused_input_id"] for r in sensitive),
                 max_logit_delta=max(r["max_logit_delta"] for r in sensitive))
    print(json.dumps(dict(entropy=parity,requests=summaries,global_inputs=state,reused_closed_inputs=reuse),indent=2))

if __name__=="__main__":
    main()
