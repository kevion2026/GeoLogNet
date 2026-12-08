"""Keep the packed blocks on disk instead of in memory.

Packing 179k blocks into Python lists cost 1.4 GB: each block is two lists of ints, and the
interpreter's per-object overhead dwarfs the data. Measured on a 15.8 GB machine with 7.7 GB free,
the resident set went from 386 MB to 1762 MB just to hold the corpus, and to 2453 MB once
training started. A laptop with less headroom would swap or be killed.

The blocks are written to a binary file and read back a batch at a time, so the resident set stays
around the size of the model plus one batch. The file lives under the work directory, which on
ModelScope is the persistent one, and is removed when the store is closed.
"""

from __future__ import annotations

import struct
from pathlib import Path

_HEADER = struct.Struct("<II")


def encode_block(sequence, labels) -> bytes:
    """One block as bytes: two length-prefixed int32 arrays."""
    return (_HEADER.pack(len(sequence), len(labels))
            + struct.pack("<%di" % len(sequence), *sequence)
            + struct.pack("<%di" % len(labels), *labels))


def decode_block(raw: bytes):
    count, label_count = _HEADER.unpack(raw[:8])
    offset = 8
    sequence = list(struct.unpack("<%di" % count, raw[offset:offset + 4 * count]))
    offset += 4 * count
    labels = list(struct.unpack("<%di" % label_count, raw[offset:offset + 4 * label_count]))
    return sequence, labels


class BlockStore:
    """Packed blocks on disk, read a batch at a time.

    The file is written once and then read sequentially. A random access would need an index and a
    seek per block; the training loop draws batches in order, so the store keeps a cursor and
    refills it when it runs out, which keeps the reads sequential and the memory flat.
    """

    def __init__(self, blocks, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "blocks.bin"
        self.offsets = []
        with self.path.open("wb") as handle:
            for sequence, labels in blocks:
                self.offsets.append(handle.tell())
                handle.write(encode_block(sequence, labels))
        self.count = len(self.offsets)
        self._handle = None
        self._cursor = 0

    def __len__(self):
        return self.count

    def _open(self):
        if self._handle is None:
            self._handle = self.path.open("rb")
            self._cursor = 0
        return self._handle

    def take(self, count):
        """Read the next ``count`` blocks, wrapping around when the file runs out."""
        handle = self._open()
        if self._cursor >= self.offsets[-1] + 1 if self.offsets else True:
            handle.seek(0)
            self._cursor = 0
        picked = []
        for _ in range(count):
            if self._cursor >= len(self.offsets):
                handle.seek(0)
                self._cursor = 0
            start = self.offsets[self._cursor]
            end = self.offsets[self._cursor + 1] if self._cursor + 1 < len(self.offsets) \
                else self.path.stat().st_size
            handle.seek(start)
            picked.append(decode_block(handle.read(end - start)))
            self._cursor += 1
        return picked

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        try:
            self.path.unlink()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
