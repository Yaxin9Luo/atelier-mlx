import unittest
from array import array
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from atelier_mlx.encoding import MAX_SPANS, START, TextSpans, line_safe, pieces, supports
from atelier_mlx.engine import Counter
from atelier_mlx.protocol import ContextFull, qwen_tokens
from atelier_mlx.resident import Branches, Prompt
from atelier_mlx.telemetry import sanitize

from .support import PLAN, TEXT, request


class Fake:
    def __init__(self):
        self.encoded = 0

    def encode(self, body, add_special_tokens):
        assert not add_special_tokens
        self.encoded += len(body)
        return list(body.encode())

    def apply_chat_template(self, messages, **opts):
        text = "".join(START + m["content"] for m in messages)
        return self.encode(text, False) if opts["tokenize"] else text


class EncodingTests(unittest.TestCase):
    def test_large_standby_counts_split_but_never_retain_the_input(self):
        counter = Counter(TEXT, PLAN, self.tok, None, None)
        short = request()
        large = request(messages=[dict(role="user", content="abc " * 20000)])
        wide = replace(large, preflight=True)
        with patch("atelier_mlx.engine.supports", return_value=True):
            self.assertIsNone(counter._encoding(short, counting=True))
            self.assertIsNone(counter._encoding(replace(wide, images=[object()]), counting=True))
            probe = counter._encoding(wide, counting=True)
            self.assertIsNotNone(probe)
            self.assertEqual(counter.prepare(wide, count=True), len(START) + 80000)
            with self.assertRaises(ContextFull):
                counter.prepare(large, count=True)
            self.assertIsNot(probe.owner, counter._encoding(wide, counting=True).owner)
        self.assertIsNone(counter._encoding(wide, counting=True))
        self.assertFalse(counter.windows.cuts)

    def setUp(self):
        self.tok = Fake()
        self.cache = TextSpans(self.tok, 8000)
        self.a = START + "A" * 3000
        self.b = START + "B" * 2100

    def run_turn(self, body, scope="first"):
        enc = self.cache.prepare(scope)
        stats = {}
        ids = enc(body)
        enc.commit(ids, stats)
        self.assertEqual(ids, list(body.encode()))
        self.assertEqual(stats, sanitize(stats))
        return stats.get("tokenizer_reused", 0)

    def test_no_cross_scope_or_invalidated_reuse(self):
        self.assertEqual(self.run_turn(self.a), 0)
        self.assertEqual(self.run_turn(self.a + self.b), len(self.a))
        self.assertEqual(self.run_turn(self.b + self.a), len(self.a + self.b))
        self.assertEqual(self.run_turn(self.a, "second"), 0)
        self.cache.clear()
        self.assertEqual(self.run_turn(self.a, "second"), 0)
        self.assertEqual(self.run_turn("no boundary" + self.a, "second"), 0)
        self.assertFalse(self.cache.spans)

    def test_project_round_trip_never_changes_count_or_borrows_foreign_ids(self):
        self.run_turn(self.a, "a")
        pool = Branches(1)
        p = Prompt(list(self.a.encode()), None, 2048)
        original = p.charge
        pool.park("a", p, spans=self.cache)
        self.assertGreater(pool.used, original)
        self.assertEqual(pool.used, p.charge)
        self.run_turn(self.b, "b")
        self.assertFalse(list(pool.indexes("b")))
        # Even a mismatched index passed by an over-broad caller is ignored.
        for scope, hits in (("b", 0), ("new", 0), ("a", len(self.a))):
            enc = self.cache.prepare(scope, parked=pool.indexes("a"))
            before = self.tok.encoded
            self.assertEqual(enc(self.a), list(self.a.encode()))
            self.assertEqual(self.tok.encoded - before, len(self.a) - hits)
        self.assertEqual(self.cache.scope, "b")
        enc = self.cache.prepare("a", parked=pool.indexes("a"))
        ids = enc(self.a + self.b)
        stats = {}
        enc.commit(ids, stats)
        self.assertEqual(ids, list((self.a + self.b).encode()))
        self.assertEqual(stats["tokenizer_parked"], len(self.a))
        self.assertEqual(stats["tokenizer_reused"], len(self.a))
        self.assertEqual(sanitize(stats), stats)
        with self.subTest("no lifetime extension from a count"):
            self.assertEqual(pool.expire(2, now=p.parked_at + 3), p.charge)
            self.assertEqual(pool.used, 0)
            self.assertFalse(list(pool.indexes("a")))

    def test_drop_tokenizer_index_before_displacing_a_physical_page(self):
        self.run_turn(self.a, "a")
        pool = Branches(1)
        a = Prompt(list(self.a.encode()), None, 2048)
        b = Prompt(list(self.b.encode()), None, 2048)
        pool.budget = a.charge + b.charge
        pool.park("a", a, spans=self.cache)
        self.assertIsNotNone(a.tokens)
        self.run_turn(self.b, "b")
        pool.park("b", b, spans=self.cache)
        self.assertEqual(pool.used, pool.budget)
        self.assertIsNone(a.tokens)
        self.assertIsNone(b.tokens)
        self.assertEqual(pool.evictions, 0)
        self.assertEqual(len(pool.idle), 2)

    def test_retains_only_actual_choice(self):
        enc = self.cache.prepare("first")
        enc(self.a + self.b)
        kept = enc(self.a)
        enc(self.b)
        enc.commit(kept, {})
        self.assertEqual(self.run_turn(self.b), 0)
        before = self.cache.spans.copy()
        count = self.cache.prepare("another")
        count(self.a)
        self.assertEqual(self.cache.spans, before)
        self.assertEqual(self.run_turn(self.b), len(self.b))
        self.run_turn(self.a * 4)
        self.assertFalse(self.cache.spans)
        self.run_turn(START * (MAX_SPANS + 1))
        self.assertFalse(self.cache.spans)

    def test_default_path_survives_unrecognized_templates_and_small_requests(self):
        self.assertFalse(supports(self.tok))
        self.assertFalse(line_safe(self.tok))
        messages = [{"role": "user", "content": "one"}]
        enc = self.cache.prepare("first")
        ids = qwen_tokens(self.tok, messages, [], "off", encoding=enc)
        self.assertEqual(ids, qwen_tokens(self.tok, messages, [], "off"))
        enc.commit(ids, {})
        self.assertFalse(self.cache.spans)

    def test_probes_share_only_request_local_work_until_commit(self):
        enc = self.cache.prepare("first")
        enc(self.a + self.b)
        revised = enc(self.a)
        self.assertEqual(self.tok.encoded, len(self.a + self.b))
        self.assertFalse(self.cache.spans)
        stats = {}
        enc.commit(revised, stats)
        self.assertEqual(stats["tokenizer_reused"], 0)
        self.assertEqual(stats["tokenizer_local"], len(self.a))
        self.assertEqual(stats, sanitize(stats))
        self.assertFalse(enc.staged)
        self.assertEqual(self.run_turn(self.b), 0)

    def test_source_boundaries_and_newlines(self):
        text = START + ("x" * 17000) + "\r\n     \n\t  ready\n" + ("a" * 17000) + "\r\n b"
        original = list(pieces(text, False))
        self.assertEqual(original, [text])
        split = list(pieces(text, True))
        self.assertEqual("".join(split), text)
        self.assertEqual(len(split), 3)
        self.assertTrue(split[0].endswith("\r\n     \n"))
        self.assertTrue(split[1].startswith("\t  ready"))
        self.assertTrue(split[-1].startswith(" b"))

    def test_oversized_preflight_uses_compact_ids_without_retaining_the_draft(self):
        self.cache.lines = True
        enc = self.cache.prepare("scope")
        text = START + ("    f(1)\r\n" * 17000)
        oversize = enc(text)
        self.assertIsInstance(oversize, array)
        self.assertEqual(list(oversize), list(text.encode()))
        self.assertLessEqual(enc.staged_size, self.cache.limit)
        self.assertFalse(enc.pending)
        chosen = enc(self.a)
        enc.commit(chosen, {})
        self.assertEqual(self.run_turn(self.a, "scope"), len(self.a))

    def test_long_file_index_is_bounded_and_drops_unselected_and_cross_scope_sources(self):
        bank = TextSpans(self.tok, 131072)
        bank.lines = True
        source = START + "".join(f"def load_{n}(): return {n}\n" for n in range(1400))
        for scope in ("first", "first", "second"):
            same = bank.scope == scope
            enc = bank.prepare(scope)
            enc(source + "extra")
            ids = enc(source)
            stats = {}
            enc.commit(ids, stats)
            self.assertEqual(ids, list(source.encode()))
            self.assertEqual(len(bank.files), 1)
            self.assertEqual(stats["tokenizer_reused"], len(ids) if same else 0)
            self.assertLessEqual(sum(map(len, bank.files.values())), MAX_SPANS)
        bank.clear()
        self.assertFalse(bank.files)

    def test_decline_nondeterministic_or_sanitizing_tokenizers(self):
        wrapper = SimpleNamespace(_tokenizer=type("Qwen2Tokenizer", (), {})(), _chat_template=None)
        base = wrapper._tokenizer
        base.sanitize_control_tokens = True
        self.assertFalse(supports(wrapper))
        base.sanitize_control_tokens = base.split_special_tokens = False
        model = type("BPE", (), {"dropout": 0.2})()
        base.backend_tokenizer = SimpleNamespace(
            encode_special_tokens=False, normalizer=type("NFC", (), {})(), model=model
        )
        base.added_tokens_decoder = {
            1: SimpleNamespace(
                content=START,
                special=True,
                normalized=False,
                lstrip=False,
                rstrip=False,
                single_word=False,
            )
        }
        self.assertFalse(supports(wrapper))
        model.dropout = None
        self.assertTrue(supports(wrapper))
        base.added_tokens_decoder[2] = SimpleNamespace(content="overlaps<|im")
        self.assertFalse(supports(wrapper))
        base.added_tokens_decoder.pop(2)
        base.added_tokens_decoder[1].normalized = True
        self.assertFalse(supports(wrapper))
