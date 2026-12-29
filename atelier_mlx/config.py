"""Stat-only model discovery. Neither 'doctor' nor 'link' imports MLX."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

GIB = 1024**3
MIB = 1024**2
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
VERSIONS = {"mlx": "0.33.0", "mlx-lm": "0.32.2", "transformers": "5.27.1", "mlx-vlm": "0.8.6"}


def home() -> Path:
    base = Path.home() / (
        "Library/Application Support" if platform.system() == "Darwin" else ".local/share"
    )
    return Path(os.environ.get("ATELIER_HOME", base / "AtelierMLX")).expanduser().resolve()


def private_dir(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if folder.is_symlink() or folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
        raise ValueError(f"Use a private directory owned by you (mode 700): {folder}")
    return folder


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load_json(path):
    return json.loads(read(path))


def save(path, data):
    private_dir(path.parent)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def safe_name(name):
    if not NAME.fullmatch(name):
        raise ValueError("Use a short model alias with letters, digits, dashes or underscores")
    return name


def sysctl(name):
    if platform.system() != "Darwin":
        return ""
    try:
        return (
            subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", name], stderr=subprocess.DEVNULL, timeout=2
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        return ""


def pressure():
    val = sysctl("kern.memorystatus_vm_pressure_level")
    return int(val) if val.isdigit() else 0


def packages():
    result = {}
    for name in VERSIONS:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


@dataclass(frozen=True)
class Hardware:
    chip: str
    memory: int
    supported: bool

    @classmethod
    def detect(cls):
        return cls(
            sysctl("machdep.cpu.brand_string") or platform.machine(),
            int(sysctl("hw.memsize") or 0),
            platform.system() == "Darwin" and platform.machine() == "arm64",
        )

    def public(self):
        return dict(chip=self.chip, memory_gib=round(self.memory / GIB, 1), supported=self.supported)


def fingerprint(path):
    # Used only for local tuning invalidation. Not an integrity check for untrusted downloads.
    h = hashlib.sha256()
    for file in sorted(path.iterdir()):
        if file.suffix in {".json", ".jinja", ".safetensors", ".txt"} and file.is_file():
            st = file.stat()
            h.update(f"{file.name}:{st.st_size}:{st.st_mtime_ns}".encode())
            if file.name == "config.json":
                h.update(file.read_bytes())
    return h.hexdigest()


def weights(path):
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("Expected a local MLX model folder with config.json")
    files = {p.name: p.stat().st_size for p in path.glob("*.safetensors") if p.is_file()}
    if not files or any(n == 0 for n in files.values()):
        raise ValueError("Missing or empty safetensors weights")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        expected = set(load_json(index)["weight_map"].values())
        if not expected or not expected.issubset(files):
            raise ValueError("Missing safetensors shards in model index")
    cfg = load_json(path / "config.json")
    if cfg.get("auto_map") or cfg.get("model_file"):
        raise ValueError("Custom model code is not supported")
    return cfg, sum(files.values())


PAGE_ROWS = 256


def validate_kv(bits, group):
    if type(bits) is not int or bits not in (4, 8, 16):
        raise ValueError("Expected a 4, 8 or 16 bit attention cache")
    if type(group) is not int or group not in (32, 64):
        raise ValueError("Expected an attention group size of 32 or 64")


def attention_stride(native_bytes, bits, group=64):
    """Payload across all full-attention layers, per position, for one stream."""
    validate_kv(bits, group)
    # One pair of half-precision affine parameters per group.
    return native_bytes if bits == 16 else native_bytes * (group * bits + 32) // (group * 16)


def recurrent_bytes(text, count):
    """Estimate one independent GDN checkpoint in the pinned hybrid runtime."""
    if count == 0:
        return 0
    keys = (
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    )
    if count < 0 or any(type(text.get(k)) is not int or text[k] <= 0 for k in keys):
        return None
    if text.get("dtype", text.get("torch_dtype")) not in ("bfloat16", "float16"):
        return None
    kh, vh, kd, vd, kernel = (text[k] for k in keys)
    # fp32 recurrent state + the preceding kernel-1 rows of half-precision QKV
    return count * (4 * vh * kd * vd + 2 * (kernel - 1) * (2 * kh * kd + vh * vd))


@dataclass(frozen=True)
class Model:
    alias: str
    path: Path
    draft: Path | None
    family: str
    bits: int
    size: int
    limit: int
    kv_bytes: int
    identity: str
    draft_kind: str = "mtp"
    snapshot_bytes: int | None = None

    @property
    def widths(self):
        if not self.draft:
            return (1,)
        return (1, 3, 5, 8) if self.draft_kind == "dflash" else (1, 2, 3)

    @property
    def vision(self):
        return self.family == "qwen3_5"

    def public(self):
        return dict(
            alias=self.alias,
            family=self.family,
            bits=self.bits,
            weights_gib=round(self.size / GIB, 2),
            context=self.limit,
            kv_bytes=self.kv_bytes,
            snapshot_bytes=self.snapshot_bytes if self.vision else 0,
            vision=self.vision,
            draft=bool(self.draft),
            **({"draft_kind": "dflash"} if self.draft and self.draft_kind == "dflash" else {}),
        )

    @classmethod
    def inspect(cls, alias, path, draft=None):
        safe_name(alias)
        path = Path(path).expanduser().resolve()
        cfg, size = weights(path)
        family = cfg.get("model_type")
        if family not in ("qwen3", "qwen3_5"):
            raise ValueError(
                "This release supports dense Qwen3 text and Qwen3.5-family MLX vision models"
            )
        if not (path / "tokenizer.json").is_file():
            raise ValueError("Missing local tokenizer.json")
        tok = (
            load_json(path / "tokenizer_config.json")
            if (path / "tokenizer_config.json").is_file()
            else {}
        )
        if tok.get("auto_map"):
            raise ValueError("Custom tokenizer code is not supported")
        text = cfg.get("text_config", cfg)
        if text.get("use_sliding_window") or text.get("sliding_window"):
            raise ValueError("Rotating KV caches are not supported")
        layers = int(text["num_hidden_layers"])
        if family == "qwen3_5":
            if not cfg.get("vision_config") or not (path / "preprocessor_config.json").exists():
                raise ValueError("Vision model needs a local processor and vision tower")
            if "layer_types" in text:
                layers = text["layer_types"].count("full_attention")
            else:
                layers //= int(text["full_attention_interval"])
        dim = int(text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"])
        kv_bytes = 4 * layers * int(text["num_key_value_heads"]) * dim
        if kv_bytes <= 0:
            raise ValueError("Invalid KV configuration")
        bits = int((cfg.get("quantization") or {}).get("bits", 16))
        identity = fingerprint(path)
        kind = "mtp"
        if draft:
            draft = Path(draft).expanduser().resolve()
            dc, ds = weights(draft)
            if dc.get("architectures") == ["DFlash2DraftModel"]:
                kind = "dflash"
                df = dc.get("dflash_config") or {}
                if (
                    family != "qwen3_5"
                    or text.get("hidden_size") != 5120
                    or text.get("vocab_size") != 248320
                    or text.get("num_attention_heads") != 24
                    or text.get("num_hidden_layers") != 64
                    or dc.get("model_type") != "qwen3"
                    or dc.get("num_hidden_layers") != 5
                    or any(dc.get(k) != text.get(k) for k in ("hidden_size", "vocab_size"))
                    or dc.get("num_target_layers") != 64
                    or df.get("target_layer_ids") != [5, 19, 33, 47, 61]
                    or df.get("block_size") != 8
                    or df.get("mask_token_id") != 248070
                    or (dc.get("quantization") or {}).get("bits") != 4
                ):
                    raise ValueError("Expected a matching locally quantized 4-bit 27B DFlash 2 drafter")
            elif (
                family != "qwen3_5"
                or dc.get("model_type") != "qwen3_5_mtp"
                or any(
                    dc.get("text_config", {}).get(k) != text.get(k)
                    for k in ("hidden_size", "vocab_size")
                )
            ):
                raise ValueError("Incompatible MTP drafter")
            identity += fingerprint(draft)
            size += ds
        return cls(
            alias,
            path,
            draft,
            family,
            bits,
            size,
            int(text["max_position_embeddings"]),
            kv_bytes,
            identity,
            kind,
            recurrent_bytes(text, int(text["num_hidden_layers"]) - layers),
        )


def registry():
    path = home() / "models.json"
    return load_json(path) if path.is_file() else {}


def resolve(alias):
    entry = registry().get(safe_name(alias))
    if not entry:
        raise ValueError("Unknown local model. Run 'atelier-mlx link NAME DIRECTORY' first.")
    return Model.inspect(alias, entry["model"], entry.get("draft"))


def link(model, replace=False):
    reg = registry()
    entry = {"model": str(model.path), "draft": str(model.draft) if model.draft else None}
    if model.alias in reg and entry != reg[model.alias] and not replace:
        raise ValueError("Alias already exists. Use --replace to change it")
    reg[model.alias] = entry
    save(home() / "models.json", reg)


def require_runtime(spec, hw):
    if not hw.supported:
        raise ValueError("Use an Apple Silicon Mac for live inference")
    installed = packages()
    for k, expected in VERSIONS.items():
        if k == "mlx-vlm" and not spec.vision:
            continue
        if installed[k] != expected:
            raise ValueError(
                f"Expected {k}=={expected}. Run ./install.sh " + ("vision" if spec.vision else "text")
            )
    if pressure() >= 2:
        raise ValueError("macOS reports memory pressure. Retry when pressure is normal")


@dataclass(frozen=True)
class Policy:
    context: int
    output: int
    prefill: int
    block: int
    long_block: int
    threshold: int = 65536
    cache_edits: bool = False
    compact_tools: bool = False
    hot_mib: int = 0
    kv_bits: int = 16
    lookup: int = 0
    resume_input: bool = False
    grouped_kv: bool = False
    kv_group: int = 64
    aligned_prefill: bool = False
    keep_symbols: bool = False
    trim_excerpts: bool = False
    tiled_verify: bool = False
    follow_lines: bool = False
    warm_lines: bool = False

    def __post_init__(self):
        if type(self.keep_symbols) is not bool or self.keep_symbols and not self.compact_tools:
            raise ValueError("--keep-symbols requires --compact-tools")
        if type(self.trim_excerpts) is not bool or self.trim_excerpts and not self.compact_tools:
            raise ValueError("--trim-excerpts requires --compact-tools")
        if type(self.aligned_prefill) is not bool:
            raise ValueError("Invalid prefill alignment")
        if type(self.tiled_verify) is not bool:
            raise ValueError("Invalid verifier selection")
        if type(self.follow_lines) is not bool or self.follow_lines and not self.compact_tools:
            raise ValueError("--follow-lines requires --compact-tools")
        if type(self.warm_lines) is not bool or self.warm_lines and not self.follow_lines:
            raise ValueError("--warm-lines requires --follow-lines")
        if type(self.grouped_kv) is not bool or (self.grouped_kv and self.kv_bits not in (4, 8)):
            raise ValueError("--grouped-kv requires --kv-bits 4 or 8")
        if type(self.resume_input) is not bool:
            raise ValueError("Invalid disconnect policy")
        if type(self.lookup) is not int or self.lookup not in (0, 5, 8, 16):
            raise ValueError("Expected lookup width 0, 5, 8 or 16")
        if self.lookup and self.kv_bits != 16:
            raise ValueError("Prompt lookup requires native KV precision")
        validate_kv(self.kv_bits, self.kv_group)
        if self.kv_bits == 16 and self.kv_group != 64:
            raise ValueError("--kv-group 32 requires --kv-bits 4 or 8")

    def width(self, n):
        return self.long_block if n >= self.threshold else self.block

    def chunk(self, n):
        # The unfused affine path materializes a Q x K score matrix.
        # Bound that workspace separately from the persistent KV payload.
        # Use the next (rather than previous) chunk end for the key length.
        ceiling = self.prefill
        if self.kv_bits < 16:
            ceiling = max(32, (4 * 1024**2 // max(n + self.prefill, 1) // 32) * 32)
        return min(
            self.prefill,
            ceiling,
            128 if n >= 65536 else 256 if n >= 40960 else 512 if n >= 28672 else self.prefill,
        )

    def check(self, n, cap):
        if n < 1 or cap < 1 or cap > self.output or n + cap > self.context:
            raise ValueError("Request exceeds local input + output budget")

    def public(self):
        data = asdict(self)
        # The default plan participates in the existing SSD namespace.
        if not self.cache_edits:
            data.pop("cache_edits")
        if not self.compact_tools:
            data.pop("compact_tools")
        if not self.keep_symbols:
            data.pop("keep_symbols")
        if not self.trim_excerpts:
            data.pop("trim_excerpts")
        if not self.hot_mib:
            data.pop("hot_mib")
        if self.kv_bits == 16:
            data.pop("kv_bits")
        if self.kv_group == 64:
            data.pop("kv_group")
        if not self.lookup:
            data.pop("lookup")
        if not self.resume_input:
            data.pop("resume_input")
        if not self.grouped_kv:
            data.pop("grouped_kv")
        if not self.aligned_prefill:
            data.pop("aligned_prefill")
        if not self.tiled_verify:
            data.pop("tiled_verify")
        if not self.follow_lines:
            data.pop("follow_lines")
        if not self.warm_lines:
            data.pop("warm_lines")
        return data


def policy(
    spec,
    hw,
    context=None,
    output=None,
    block=None,
    prefill=None,
    *,
    hot_mib=0,
    kv_mib=None,
    kv_bits=16,
    kv_group=64,
):
    # Reserve space for the OS, MLX temporaries, vision and fixed recurrent states.
    # Only full-attention layers contribute to the per-token slope.
    if type(hot_mib) is not int or not 0 <= hot_mib <= 4096:
        raise ValueError("Idle branch budget must be between 0 and 4096 MiB")
    available = (
        int(hw.memory * 0.76) - spec.size - int((3.8 if spec.vision else 1.6) * GIB) - hot_mib * MIB
    )
    limit = min(spec.limit, (available // spec.kv_bytes // 256) * 256, 114688 if spec.vision else 65536)
    if limit < 1024:
        raise ValueError("Insufficient estimated unified memory for this model")
    stride = attention_stride(spec.kv_bytes, kv_bits, kv_group)
    if kv_mib is not None:
        if type(kv_mib) is not int or not 1 <= kv_mib <= 32768:
            raise ValueError("Active KV target must be between 1 and 32768 MiB")
        # Leave one extra page for lookahead and alignment. Do not raise
        # the native admission ceiling when the stored KV is quantized.
        pages = kv_mib * MIB // (stride * PAGE_ROWS)
        limit = min(limit, (pages - 1) * PAGE_ROWS)
        if limit < 512 or (context is not None and context > limit):
            raise ValueError(
                f"--kv-mib too small for this window (needs >=512, allows {max(0, limit)} positions)"
            )
    context = min(limit, 32768) if context is None else context
    if not 512 <= context <= limit:
        raise ValueError(f"Requested context outside the estimated budget (512–{limit})")
    output = min(4096, context // 4) if output is None else output
    if not 1 <= output < context:
        raise ValueError("Output limit must fit inside the context")
    if block is not None and block not in spec.widths:
        raise ValueError(f"Expected a block width from {spec.widths} for this model/drafter")
    if prefill is not None and not 32 <= prefill <= 2048:
        raise ValueError("Prefill chunk must be 32–2048")
    return Policy(
        context,
        output,
        prefill or (768 if spec.vision else 512),
        block or (5 if spec.draft_kind == "dflash" else spec.widths[-1]),
        block or (spec.widths[1] if spec.draft else 1),
        hot_mib=hot_mib,
        kv_bits=kv_bits,
        kv_group=kv_group,
    )
