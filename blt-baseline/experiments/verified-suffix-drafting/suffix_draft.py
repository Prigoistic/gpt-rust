"""Copy proposals from bounded committed byte history in the B1 greedy harness."""


class SuffixDraft:
    def __init__(self):
        self.history = bytearray()

    def commit(self, ids):
        for symbol in ids:
            if symbol < 4:
                self.history.clear()  # never match across BOS, EOS or another special
            else:
                self.history.append(symbol - 4)
        del self.history[:-2048]

    def propose(self, count):
        history = self.history
        for length in range(min(16, len(history) - 1), 3, -1):
            index = history.rfind(history[-length:], 0, len(history) - 1)
            if index >= 0:
                # Overlapping matches recur periodically, e.g. indentation.
                start = index + length
                continuation = history[start:start + count]
                copies = (count + len(continuation) - 1) // len(continuation)
                return [byte + 4 for byte in (continuation * copies)[:count]]
        return None
