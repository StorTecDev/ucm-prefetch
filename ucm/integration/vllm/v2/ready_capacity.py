"""Completion checks for the early scheduler's logical protection window."""

from collections import Counter
from collections.abc import Mapping


def prefix_length(keys: tuple[bytes, ...], width: int, capacity: int) -> int:
    """Count contiguous complete chunks fitting the unique-block budget.

    Args:
        keys: Chunk-major lookup keys, including every shard.
        width: Number of keys required for a complete chunk.
        capacity: Maximum protected unique blocks.

    Returns:
        Number of usable chunks, excluding any partial final chunk.
    """
    if len(keys) <= capacity:
        return len(keys) // width
    seen = set()
    for index, block in enumerate(keys):
        seen.add(block)
        if len(seen) > capacity:
            return index // width
    return len(keys) // width


def completion_safe(
    capacity: int,
    bounds: Mapping[str, frozenset[bytes]],
    held: Mapping[str, set[bytes]],
) -> bool:
    """Check whether all partial holders can finish in some order.

    Args:
        capacity: Early logical window, after reserving demand space.
        bounds: Maximum prefix dependencies for each preparing request.
        held: Unique references by partial holder after a proposed grant.

    Returns:
        True if a sequence of completions exists. Already runnable requests
        and final LOADs can release independently and do not enter this
        simulation. Actual availability is checked against all live credits.
    """
    owners = Counter(block for blocks in held.values() for block in blocks)
    free = capacity - len(owners)
    if free < 0:
        return False
    pending = list(held)
    live = set(owners)
    while pending:
        blocked = []
        for key in pending:
            if len(bounds[key] - live) > free:
                blocked.append(key)
                continue
            # Only the last reference frees a slot. Removing one live key
            # increases both free and any dependent's missing count by one.
            for block in held[key]:
                owners[block] -= 1
                if not owners[block]:
                    live.remove(block)
                    free += 1
        if len(blocked) == len(pending):
            return False
        pending = blocked
    return True
