"""Single-request incremental entropy pilot for the pinned BLT model.

Only the entropy transformer is cached. The verifier re-prefills on any change
to the committed prefix. This experimental adapter owns its model exclusively.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time

import torch
from blt_baseline.entropy import LengthAwarePatcher
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT


class LayerState:
    def __init__(self, window):
        self.window = window
        self.k = self.v = None
        self.prefill = False
        self.start = 0

    def update(self, k, v, positions):
        if self.prefill:
            start = max(self.start, k.size(1) - self.window + 1)
            self.k, self.v = k[:, start:].clone(), v[:, start:].clone()
            return k, v
        if self.k is not None:
            k, v = torch.cat((self.k, k), 1), torch.cat((self.v, v), 1)
        self.k, self.v = k[:, 1-self.window:], v[:, 1-self.window:]
        return k, v


class IncrementalEntropy(LengthAwarePatcher):
    def __init__(self, native):
        super().__init__(native, microbatch_size=1)
        model = native.entropy_model
        assert model.attn_bias_type == "local_block_causal" and model.sliding_window > 1
        self.states = [LayerState(model.sliding_window) for _ in model.layers]
        self.prefix = self.history = None
        self.chunk = getattr(model, "max_length", 8192)

    @contextmanager
    def attach(self):
        layers = [layer.attention for layer in self.native.entropy_model.layers]
        if any(hasattr(a, "kv_cache") for a in layers):
            raise RuntimeError("experiment needs exclusive entropy model ownership")
        try:
            for attention, state in zip(layers, self.states):
                attention.kv_cache = state
            yield
        finally:
            for attention in layers:
                del attention.kv_cache

    def reset(self):
        self.prefix = self.history = None
        for state in self.states:
            state.k = state.v = None

    @torch.inference_mode()
    def scores(self, tokens):
        from bytelatent.data.patcher import entropy
        if tokens.shape[0] != 1:
            self.reset()
            return super().scores(tokens)
        model = self.native.entropy_model
        n = tokens.size(1)
        extends = (self.prefix is not None and n == self.prefix.size(1)+1
                   and torch.equal(self.prefix, tokens[:, :-1]))
        try:
            with self.attach():
                if extends:
                    pos = (n-1) % self.chunk
                    if pos == 0 or self.prefix[0,-1].item() == model.eos_id:
                        for state in self.states:
                            state.k = state.v = None
                    for state in self.states:
                        state.prefill = False
                    # Exactly one query; every stored key belongs to its visible window.
                    logits = model(tokens[:, -1:], tok_idx=torch.tensor([pos], device=tokens.device),
                                   attn_impl="sdpa", mask="all_visible")
                    history = torch.cat((self.history, entropy(logits)), 1)
                else:
                    chunks = []
                    for part in tokens.split(self.chunk, dim=1):
                        eos = torch.where(part[0] == model.eos_id)[0]
                        start = int(eos[-1])+1 if len(eos) else 0
                        for state in self.states:
                            state.prefill, state.start = True, start
                        chunks.append(entropy(model(part)))
                    history = torch.cat(chunks, 1)
            self.prefix = tokens.clone()
            self.history = history
            # The parent's near-threshold fallback can overwrite its score argument.
            return history.clone()
        except Exception:
            self.reset()
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = Config.load(args.config.resolve())
    model = NativeBLT(cfg)
    reference = model.patcher
    candidate = IncrementalEntropy(reference.native)
    def emit(**data):
        print("OBS "+json.dumps(data),flush=True)
    emit(kind="setup", gpu=torch.cuda.get_device_name(), torch=torch.__version__, upstream=cfg.upstream_revision,
         main=Path(cfg.blt_snapshot).name, entropy=Path(cfg.entropy_snapshot).name)
    for n in (31,510,8190):
        ids = torch.arange(n+6,device=model.device).remainder(180).add(40)[None,:]
        ids[:,n+2] = reference.native.entropy_model.eos_id
        candidate.reset()
        maxerr = 0.0
        for end in range(n,n+7):
            prefix = ids[:,:end]
            a,b = reference.scores(prefix),candidate.scores(prefix)
            torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-4)
            maxerr=max(maxerr,(a-b).abs().max().item())
            # Check thresholds with the native boundary implementation.
            pa,_=reference.native.patch(prefix,entropies=a,include_next_token=True)
            pb,_=reference.native.patch(prefix,entropies=b,include_next_token=True)
            assert torch.equal(pa,pb)
        changed=ids.clone()
        changed[0,-2]=17
        torch.testing.assert_close(reference.scores(changed),candidate.scores(changed),atol=1e-4,rtol=1e-4)
        emit(kind="parity",start=n,steps=7,alternate_suffix=True,max_abs_entropy_error=maxerr)
    for name,prompt in {
        "prose":"The train pulled into the station just before dawn. On the empty platform,",
        "code":"def sum_even(numbers):\n    total = 0\n    for number in numbers:\n        if",
        "long":"On Monday we walked down to the harbor to take measurements. "*16,
    }.items():
        gold=None
        for rep in range(6):
            order=["reference","incremental"] if rep%2==0 else ["incremental","reference"]
            for mode in order:
                model.patcher=reference if mode=="reference" else candidate
                candidate.reset()
                fallback=model.patcher.fallback_rows
                torch.cuda.synchronize()
                start=time.perf_counter()
                obs=model.generate([prompt],32)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                ids=obs["ids"][0]
                if gold is None: gold=ids
                assert gold==ids
                emit(kind="request",prompt=name,text=prompt,bytes=len(prompt.encode()),rep=rep,
                     warmup=rep==0,mode=mode,seconds=elapsed,ids=ids,fallback=model.patcher.fallback_rows-fallback)
    emit(kind="done")

if __name__ == "__main__":
    main()
