"""Read Qwen function arguments without guessing a missing part of an edit.

The 27B template wraps verbatim strings in a line-delimited parameter tag.
It is a small framing convention, not XML: file content can contain quotes,
operators and markup. Do not unescape entities, trim code or parse it as Python.
"""

from __future__ import annotations

import math
import re

FUNCTION = re.compile(r"<function=([^<>\s]+)>")
PARAM = re.compile(r"\s*<parameter=([^<>\s]+)>")
CLOSE = "</parameter>"


def kinds(schema):
    if not isinstance(schema, dict):
        return ()
    value = schema.get("type")
    if isinstance(value, str):
        return (value,)
    return value if isinstance(value, list) else ()


def value_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return "integer"
    if isinstance(value, float) and math.isfinite(value):
        return "number"
    return {str: "string", dict: "object", list: "array"}[type(value)]


def validate(args, schema):
    """Check basic declared constraints. The host still owns full validation and permissions."""
    if any(field not in args for field in schema.get("required", ())):
        raise ValueError("Missing required argument")
    properties = schema.get("properties", {})
    for name, value in args.items():
        if name not in properties:
            if schema.get("additionalProperties") is False and not schema.get("patternProperties"):
                raise ValueError("Unexpected argument")
            continue
        allowed = kinds(properties[name])
        if allowed:
            kind = value_type(value)
            if kind not in allowed and not (kind == "integer" and "number" in allowed):
                raise ValueError("Unexpected argument type")


def parse_tags(raw, schemas, loads):
    opening = FUNCTION.match(raw)
    if not opening or not raw.endswith("</function>"):
        raise ValueError("Incomplete function")
    name = opening[1]
    props = schemas[name].get("properties", {})
    end = len(raw) - len("</function>")
    offset = opening.end()
    args = {}
    while offset < end:
        key = PARAM.match(raw, offset, end)
        if not key:
            if raw[offset:end].strip():
                raise ValueError("Unexpected function content")
            break
        stop = raw.find(CLOSE, key.end(), end)
        if stop < 0 or key[1] in args or raw.find("<parameter=", key.end(), stop) >= 0:
            raise ValueError("Missing or duplicate parameter boundary")
        # Remove exactly the single framing newline at either end. In
        # particular, preserve leading spaces and the final LF of patch text.
        value = raw[key.end() : stop].removeprefix("\n").removesuffix("\n")
        allowed = kinds(props.get(key[1]))
        if allowed and "string" not in allowed:
            if "boolean" in allowed and value.strip().lower() in ("true", "false"):
                value = value.strip().lower()
            value = loads(value)
        elif not allowed and value.lstrip().startswith(("{", "[")):
            # An untyped object/array is serialized as JSON by the template.
            try:
                parsed = loads(value)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                value = parsed
        args[key[1]] = value
        offset = stop + len(CLOSE)
    return dict(name=name, arguments=args)
