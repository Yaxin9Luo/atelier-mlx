"""Position and byte estimates shared by the offline planner and local API.

Never open a weight tensor, claim a process RSS bound or predict a cache hit.
"""

from __future__ import annotations

from .config import MIB, PAGE_ROWS, attention_stride
from .memory import start_budget
from .resident import ENTRY_OVERHEAD, TOKEN_OVERHEAD


def compact_at(context, cap):
    return max(1, (context - cap) * 4 // 5)


def request_budget(spec, plan, positions, *, credit=0):
    """MiB for attention growth, a spare page and one known recurrent state.

    Credit only whole pages preceding an independently usable active cursor.
    Never discount a page based on a text similarity score.
    """
    if not 0 <= credit <= positions:
        raise ValueError("Invalid attention credit")
    step = attention_stride(spec.kv_bytes, plan.kv_bits, plan.kv_group)
    rows = (positions + PAGE_ROWS - 1) // PAGE_ROWS * PAGE_ROWS + PAGE_ROWS
    rows -= credit // PAGE_ROWS * PAGE_ROWS
    state = (spec.snapshot_bytes or 0) if spec.vision else 0
    return (rows * step + state + MIB - 1) // MIB


def wake_budget(spec, plan, positions):
    """Free + file-backed floor for a cold job, not a resident-memory limit.

    Allow room for requested output, rounding, an extra KV page and one
    known hybrid state. Temporary tensors and additional snapshots can still
    raise peak memory. No parked entries are live at a cold start.
    """
    return start_budget(spec) + request_budget(spec, plan, positions)


def cold_window(spec, plan, vm, reserve):
    """Invert the real cold-admission rule, reserving the configured output.

    Only meaningful before loading weights. An empty worker has no live
    project KV to credit and no parked allocations to charge yet.
    """
    if type(reserve) is not int or reserve < 0:
        raise ValueError("Invalid memory reserve")

    def floor(prompt):
        return reserve + wake_budget(spec, plan, prompt + plan.output)

    limit = plan.context - plan.output
    room = None
    if vm is not None:
        # Check the same rounded pages, GDN charge and MiB rounding as a wake.
        # Zero means even one input position with the full reply is blocked.
        room, hi = 0, limit if vm.pressure == 1 else 0
        while room < hi:
            mid = (room + hi + 1) // 2
            if floor(mid) <= vm.reclaimable:
                room = mid
            else:
                hi = mid - 1
    return dict(
        reserve_mib=reserve,
        free_file_mib=vm.reclaimable if vm is not None else None,
        pressure=vm.pressure if vm is not None else None,
        one_input_mib=floor(1),
        full_window_mib=floor(limit),
        full_output_tokens=plan.output,
        cold_prompt_limit=room,
    )


def describe_cold(data):
    room = data["cold_prompt_limit"]
    free = data["free_file_mib"]
    lines = [
        f"Standby wake · {data['full_output_tokens']:,} output tokens and "
        f"{data['reserve_mib']:,} MiB for other apps reserved in this estimate.",
        f"With one input token: {data['one_input_mib']:,} MiB. "
        f"At the configured window: {data['full_window_mib']:,} MiB.",
    ]
    if room is None:
        lines.append("System memory reading unavailable. Current input limit unknown.")
    else:
        lines.append(
            f"Free + file-backed: {free:,} MiB. Pressure: {data['pressure']}. "
            f"Estimated cold input limit now: {room:,}."
        )
        if not room:
            lines.append("The worker would stay in standby with this reply cap.")
    lines.append("Run before loading weights. No allocation, idle branches or guarantee of peak usage.")
    return "\n".join(lines)


def estimate(spec, plan):
    fixed = spec.snapshot_bytes if spec.vision else 0
    return layouts_for(spec.kv_bytes, fixed, plan.context, plan.output, plan.hot_mib, plan.kv_group)


def layouts_for(native, fixed, context, output, hot_mib, group=64):
    rows = ((context + PAGE_ROWS - 1) // PAGE_ROWS) * PAGE_ROWS
    layouts = []
    for bits in (16, 8, 4):
        stride = attention_stride(native, bits, group)
        # Budget for a single parked entry with just one exact GDN copy.
        # Valid boundaries and other entries can only reduce usable positions.
        parked = 0
        if hot_mib:
            parked = None
            if fixed is not None:
                room = max(0, hot_mib * MIB - ENTRY_OVERHEAD - fixed)
                page = PAGE_ROWS * (stride + TOKEN_OVERHEAD)
                parked = min(context, room // page * PAGE_ROWS)
        layouts.append(
            dict(
                bits=bits,
                bytes_per_token=stride,
                window_bytes=rows * stride,
                target_mib=((rows + PAGE_ROWS) * stride + MIB - 1) // MIB,
                one_parked_prefix=parked,
            )
        )
    return dict(
        compact_hint=compact_at(context, output),
        prompt_limit=context - output,
        page_rows=PAGE_ROWS,
        snapshot_bytes=fixed,
        group=group,
        layouts=layouts,
    )


def describe(spec, plan, budget):
    lines = [
        f"{spec.alias} · {plan.context:,} total positions · {plan.output:,} output cap",
        f"With full output reserved, plan a handoff near {budget['compact_hint']:,} input "
        f"positions. Input ceiling {budget['prompt_limit']:,}.",
        "",
        "Attention       KiB/pos   Paged MiB   --kv-mib   One idle prefix*",
    ]
    for row in budget["layouts"]:
        marker = "*" if row["bits"] == plan.kv_bits else " "
        n = row["one_parked_prefix"]
        prefix = f"{n:,}" if n is not None else "unknown"
        lines.append(
            f"{marker} {row['bits']:2}-bit     {row['bytes_per_token'] / 1024:9.2f} "
            f"{row['window_bytes'] / MIB:11.2f} {row['target_mib']:10} {prefix:>18}"
        )
    fixed = budget["snapshot_bytes"]
    cost = f"{fixed / MIB:.2f} MiB" if fixed is not None else "unknown"
    lines.extend(
        [
            "",
            f"* Selected precision {plan.kv_bits} bits. Idle pool {plan.hot_mib} MiB. "
            f"One GDN snapshot {cost}.",
            "Idle estimate assumes one free pool and a matching checkpoint.",
            f"Packed KV uses groups of {plan.kv_group} and is lossy.",
            "The KV target adds one page. Excludes GDN, weights, images, drafts and workspace.",
            "This is a capacity estimate. No weights loaded.",
        ]
    )
    return "\n".join(lines)
