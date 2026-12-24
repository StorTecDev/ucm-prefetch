"""One synchronous prefix observation for the opt-in V2 early scheduler."""

from __future__ import annotations

import ctypes
import os
from contextlib import ExitStack
from pathlib import Path

_KEY_BYTES = 16


class PrefixObserver:
    """Read the hits that Posix returned for Cache's missing subsequence."""

    def __init__(self, proxy_file: str) -> None:
        # Use the very same plugin object as the Store pipeline. The GIL may
        # be released in LookupOnPrefix; the native thread is preserved.
        library = Path(proxy_file).with_name("libucm_store_lookupobserver.so")
        self._plugin = ctypes.CDLL(str(library))
        self._begin = self._plugin.UCBeginPrefixObservation
        self._begin.argtypes = []
        self._begin.restype = ctypes.c_bool
        self._end = self._plugin.UCEndPrefixObservation
        self._end.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._end.restype = ctypes.c_int64

    def begin(self) -> bool:
        return self._begin()

    def end(self) -> bytes | None:
        data = ctypes.c_void_p()
        count = self._end(ctypes.byref(data))
        if count < 0:
            return None
        return ctypes.string_at(data, count * _KEY_BYTES)


def scoring_keys(
    matched: tuple[bytes, ...], lower: bytes | None
) -> tuple[bytes, ...] | None:
    """Restrict a lower verdict to the connector's final external prefix.

    Args:
        matched: Post-truncation keys, including any ready L1 slots.
        lower: Packed lower hit subsequence from this lookup.

    Returns:
        Keys contributing to work, or None for a missing or ambiguous verdict.
    """
    if not lower or len(lower) % _KEY_BYTES:
        return None
    if len(lower) == len(matched) * _KEY_BYTES and lower == b"".join(matched):
        return matched
    # A final partial shard group or the EAGLE suffix may have been dropped.
    # Only a prefix of the lower hits can therefore appear in matched.
    pos = 0
    work = []
    for key in matched:
        if lower.startswith(key, pos) and len(key) == _KEY_BYTES:
            work.append(key)
            pos += _KEY_BYTES
            if pos == len(lower):
                break
    return tuple(work) if work else None


class PrefixReadLeases:
    """Own independent V1-compatible POSIX read leases for early attempts."""

    def __init__(self, proxy_file: str, roots: tuple[str, ...]) -> None:
        library = Path(proxy_file).with_name("libucm_store_lookupobserver.so")
        try:
            self._lock = ctypes.CDLL(str(library)).UCLockPrefix
        except (OSError, AttributeError) as exc:
            raise RuntimeError(
                "Early POSIX protection requires a matching LookupObserver library"
            ) from exc
        self._lock.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lock.restype = ctypes.c_int
        self._files = tuple(Path(root) / ".ucm_read_leases" for root in roots)
        self._held: dict[str, tuple[tuple[bytes, ...], ExitStack]] = {}

    def covers(self, request_id: str, snapshot: tuple[bytes, ...]) -> bool:
        current = self._held.get(request_id)
        return current is not None and current[0] is snapshot

    def acquire(
        self, request_id: str, snapshot: tuple[bytes, ...], keys: tuple[bytes, ...]
    ) -> None:
        """Replace an attempt's lease only after the entire new set is locked."""
        if not keys or any(len(key) != _KEY_BYTES for key in keys):
            raise ValueError("Invalid lease keys")
        # The inode must outlive every reader, including readers on other
        # schedulers. Never remove it on release or on a failed acquisition.
        flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW
        with ExitStack() as stack:
            descriptors = []
            for path in self._files:
                fd = os.open(path, flags, 0o600)
                stack.callback(os.close, fd)
                descriptors.append(fd)
            count = len(descriptors)
            result = self._lock(
                (ctypes.c_int * count)(*descriptors), count, b"".join(keys), len(keys)
            )
            if result:
                raise OSError(result, os.strerror(result))
            self.release(request_id)
            self._held[request_id] = (snapshot, stack.pop_all())

    def release(self, request_id: str) -> None:
        current = self._held.pop(request_id, None)
        if current is not None:
            current[1].close()
