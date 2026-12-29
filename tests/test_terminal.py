import threading
import unittest
from types import SimpleNamespace

from atelier_mlx.backends.terminal import bounded, limit


class TerminalTests(unittest.TestCase):
    def test_cut_exactly_once_at_first_stop_only_on_overrun(self):
        for count in range(9):
            for budget in range(count + 2):
                for index in range(count + 2):
                    row = list(range(budget))
                    stop = {index, index + 2}
                    stats = {}
                    matched, trimmed = limit(count, row, stop, stats)
                    if index < min(count - 1, len(row)):
                        self.assertEqual(trimmed, row[: index + 1])
                        self.assertEqual(matched, index)
                        self.assertEqual(stats, dict(stop_trim=count - index - 1))
                        self.assertEqual(matched + 1, len(trimmed))
                    else:
                        self.assertIs(trimmed, row)
                        self.assertEqual(matched, count)
                        self.assertFalse(stats)

    def test_worker_restores_hook_and_never_changes_batches_or_other_threads(self):
        def normal(a, rows, criteria, indices, *, uniform=False):
            return a, rows

        module = SimpleNamespace(_apply_thinking_budget=normal)
        original = ([2], [[1, 2, 3]])

        def call(criteria=None, uniform=False):
            return module._apply_thinking_budget(*original, [criteria], [0], uniform=uniform)

        def source():
            yield call()
            yield call("fixed")
            yield call(uniform=True)
            raise RuntimeError("fixture")

        stats = {}
        it = bounded(source(), module, {1}, stats)
        self.assertEqual(next(it), ([0], [[1]]))
        received = []
        thread = threading.Thread(target=lambda: received.append(call()))
        thread.start()
        thread.join()
        self.assertEqual(received, [original])
        self.assertEqual(next(it), original)
        self.assertEqual(next(it), original)
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            next(it)
        self.assertIs(module._apply_thinking_budget, normal)
        it = bounded(source(), module, {1}, stats)
        next(it)
        it.close()
        self.assertIs(module._apply_thinking_budget, normal)
