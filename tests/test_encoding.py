import unittest
from array import array
from types import SimpleNamespace

from atelier_mlx.encoding import MAX_SPANS, START, TextSpans, line_safe, pieces, supports
from atelier_mlx.protocol import qwen_tokens
from atelier_mlx.telemetry import sanitize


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
