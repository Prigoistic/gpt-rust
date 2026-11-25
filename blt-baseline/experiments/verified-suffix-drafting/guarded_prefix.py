"""Single-request reuse of padded reference scores in the incremental entropy pilot."""
import torch
from probe import IncrementalEntropy


class GuardedPrefixEntropy(IncrementalEntropy):
    def __init__(self, native):
        super().__init__(native)
        self.reference = None
        self.reuses = 0

    def reset(self):
        super().reset()
        self.reference = None

    def _save_reference(self, tokens, scores):
        eos_id = self.native.entropy_model.eos_id
        if tokens.size(0) == 1 and tokens.size(1) <= self.chunk and not (tokens == eos_id).any().item():
            self.reference = (tokens.clone(), scores.clone())
        else:
            self.reference = None

    def _suffix_uncertain(self, scores, start, cutoff):
        # start >= 1. A jump at the seam needs the last padded reference score.
        tail = scores[:, start:]
        previous = scores[:, start - 1:-1]
        if self.native.monotonicity:
            delta = tail - previous
            if start == 1:
                delta = delta[:, 1:]
            return ((delta - cutoff).abs() <= self.boundary_margin_nats).any().item()
        uncertain = ((tail - cutoff).abs() <= self.boundary_margin_nats).any()
        if self.native.threshold_add is not None:
            jumps = tail - previous
            if start == 1:
                jumps = jumps[:, 1:]
            uncertain |= ((jumps - self.native.threshold_add).abs() <= self.boundary_margin_nats).any()
        return uncertain.item()

    @torch.inference_mode()
    def patch(self, tokens, include_next_token=False, preds=None, entropies=None, threshold=None):
        cutoff = self.native.threshold if threshold is None else threshold
        regular = (tokens.size(0) == 1 and tokens.size(1) <= self.chunk and cutoff is not None
                   and preds is None and entropies is None)
        if self.reference is not None and regular:
            prefix, scores = self.reference
            n = prefix.size(1)
            if (tokens.size(1) >= n and torch.equal(tokens[:, :n], prefix)
                    and not (tokens[:, n:] == self.native.entropy_model.eos_id).any().item()):
                mixed = self.scores(tokens)
                mixed[:, :n] = scores
                if not self._suffix_uncertain(mixed, n, cutoff):
                    self.reuses += 1
                    return self.native.patch(tokens, include_next_token=include_next_token,
                                             entropies=mixed, threshold=threshold)
                result = self.native.patch(tokens, include_next_token=include_next_token, threshold=threshold)
                self.fallback_rows += 1
                self._save_reference(tokens, result[1])
                return result
        self.reference = None
        before = self.fallback_rows
        result = super().patch(tokens, include_next_token, preds, entropies, threshold)
        if regular and self.fallback_rows != before:
            self._save_reference(tokens, result[1])
        return result
