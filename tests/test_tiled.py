from unittest import TestCase
from unittest.mock import patch

from atelier_mlx.backends import target_math, tiles
from atelier_mlx.telemetry import sanitize


class TiledTests(TestCase):
    def test_only_in_scope_while_producing_tokens(self):
        seen = []

        def generate():
            try:
                for t in range(3):
                    seen.append(target_math._active.get())
                    yield t
                raise ValueError("simulated rejection")
            finally:
                seen.append("closed")

        with patch.object(target_math, "verifier", side_effect=["a", "b"]):
            a = target_math.stream(generate(), {})
            b = target_math.stream(generate(), {})
            self.assertEqual(next(a), 0)
            self.assertIsNone(target_math._active.get())
            self.assertEqual(next(b), 0)
            self.assertEqual(next(a), 1)
            a.close()
            self.assertIsNone(target_math._active.get())
            with self.assertRaisesRegex(ValueError, "simulated"):
                list(b)
            self.assertIsNone(target_math._active.get())
        self.assertEqual(seen, ["a", "b", "a", "closed", "b", "b", "closed"])

    def test_time_tile_bounds_and_counters(self):
        for width in range(3, 17):
            tile = tiles.TILES[width]
            groups = (width + tile - 1) // tile
            self.assertTrue(3 <= tile <= 6)
            wrote = [
                group * tile + pos
                for group in range(groups)
                for pos in range(tile)
                if group * tile + pos < width
            ]
            self.assertEqual(wrote, list(range(width)))
        row = dict(tiled_calls=812, gdn_blocks=96, gdn_replays=48)
        self.assertEqual(sanitize(dict(**row, raw_states=[1, 2, 3])), row)
