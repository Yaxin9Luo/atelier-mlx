"""Per-image reuse inside one immutable vision session."""

import base64
import io

from ..cache import capacity, signature
from ..config import load_json


def load_processor(path):
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor

    return Qwen3VLImageProcessor(**load_json(path / "preprocessor_config.json"))


class Pixels:
    def __init__(self, model, path, *, processor=None):
        self.pre = processor if processor is not None else load_processor(path)
        self.model = model
        self.clear()

    def clear(self):
        self.key = None
        self.feats = None
        self.grids = None
        self.hits = self.runs = 0

    def estimate(self, ids, images):
        return self.measure(ids, images, self.model.config.image_token_id, self.pre)

    @staticmethod
    def measure(ids, images, placeholder, processor):
        """Read image headers and the processor sizing rule, without a vision forward."""
        if ids.count(placeholder) != len(images):
            raise ValueError("Expected one placeholder per image")
        if not images:
            return len(ids)
        from PIL import Image

        n = len(ids) - len(images)
        pixels = 0
        for image in images:
            with Image.open(
                io.BytesIO(base64.b64decode(image["data"], validate=True)),
                formats=("PNG", "JPEG", "WEBP"),
            ) as src:
                if Image.MIME.get(src.format) != image["media_type"] or getattr(
                    src, "is_animated", False
                ):
                    raise ValueError("Expected a matching still image")
                pixels += src.width * src.height
                if src.width * src.height > 12_000_000 or pixels > 48_000_000:
                    raise ValueError("Image dimensions exceed the local limit")
                n += processor.num_image_tokens(src.height, src.width)
        return n

    def _picture(self, image):
        import mlx.core as mx
        from PIL import Image

        with Image.open(io.BytesIO(base64.b64decode(image["data"], validate=True))) as src:
            if src.width * src.height > 12_000_000:
                raise ValueError("Image dimensions exceed the local limit")
            batch = self.pre([src.convert("RGB")])
        values = mx.array(batch["pixel_values"]).astype(
            self.model.vision_tower.patch_embed.proj.weight.dtype
        )
        grid = mx.array(batch["image_grid_thw"], dtype=mx.int32)
        if grid.shape != (1, 3):
            raise ValueError("Unexpected image grid")
        result, _ = self.model.vision_tower(values, grid)
        mx.eval(result, grid)
        dims = grid.tolist()[0]
        t, h, w = dims
        if t != 1 or h * w != len(result) * self.model.config.vision_config.spatial_merge_size**2:
            raise ValueError("Incompatible visual feature grid")
        return dims, result

    def _items(self, key, images):
        import mlx.core as mx

        if not images or any(im["type"] != "base64" for im in images):
            raise ValueError("Expected inline images")
        # Only the immediately preceding pack can contribute. A new model or
        # an explicitly invalidated scope starts empty. No full history pool.
        old = {}
        if self.key:
            offset = 0
            need = set(key)
            for dig, dims in zip(self.key, self.grids.tolist(), strict=True):
                t, h, w = dims
                count = t * h * w // self.model.config.vision_config.spatial_merge_size**2
                if dig in need and dig not in old:
                    old[dig] = (dims, self.feats[offset : offset + count])
                offset += count
            if offset != len(self.feats):
                raise ValueError("Inconsistent cached image offsets")
        unique = {}
        out = []
        for img, dig in zip(images, key, strict=True):
            if dig not in old and dig not in unique:
                unique[dig] = self._picture(img)
            out.append(old[dig] if dig in old else unique[dig])
        grid = mx.array([r[0] for r in out], dtype=mx.int32)
        # Concatenating feeds the same downstream image merger. On shrink to
        # one old item do not retain a slice backed by the entire previous pack.
        blocks = [r[1] for r in out]
        if len(blocks) > 1:
            features = mx.concatenate(blocks, axis=0)
        elif old:
            v = blocks[0]
            features = mx.concatenate([v[:1], v[1:]], axis=0)
        else:
            features = blocks[0]
        mx.eval(features, grid)
        self.item_runs = len(unique)
        self.item_hits = len(key) - self.item_runs
        return grid, features

    def encode(self, ids, images):
        import mlx.core as mx

        cfg = self.model.config
        sig = signature(ids, images, pad=cfg.image_token_id)
        key = tuple(s[1] for s in sig)
        self.hit = key == self.key
        if self.hit:
            self.hits += 1
            self.item_runs = 0
            self.item_hits = len(images)
        else:
            g, feats = self._items(key, images)
            self.grids, self.feats, self.key = g, feats, key
            self.runs += 1
            mx.clear_cache()
        out = []
        anchors = []
        cursor = 0
        for i, (t, h, w) in enumerate(self.grids.tolist()):
            p, dig = sig[i]
            if not (
                0 < p < len(ids) - 1
                and ids[p - 1] == cfg.vision_start_token_id
                and ids[p + 1] == cfg.vision_end_token_id
            ):
                raise ValueError("Invalid image markers")
            out.extend(ids[cursor:p])
            anchors.append((len(out), dig))
            out.extend([cfg.image_token_id] * (t * h * w // cfg.vision_config.spatial_merge_size**2))
            cursor = p + 1
        out.extend(ids[cursor:])
        if out.count(cfg.image_token_id) != len(self.feats):
            raise ValueError("Inconsistent image tokens and features")
        return out, anchors

    def chunk(self, ids, a, b):
        import mlx.core as mx

        cfg = self.model.config
        local = ids[a:b]
        count = local.count(cfg.image_token_id)
        if not count:
            return None
        off = ids[:a].count(cfg.image_token_id)
        ii = mx.array([local])
        text = self.model.language_model.model.embed_tokens(ii)
        embeds, _ = self.model.merge_input_ids_with_image_features(
            self.feats[off : off + count], text, ii, cfg.image_token_id, cfg.video_token_id
        )
        return embeds


def reserve(caches, wanted):
    """Grow full-attention caches in succession. Avoid 16 simultaneous large copies."""
    import mlx.core as mx

    for c in caches:
        if not hasattr(c, "offset"):
            continue
        if c.keys is None:
            continue
        if capacity(c) < wanted:
            mx.eval(c.prefix_cache_reserve(wanted))
