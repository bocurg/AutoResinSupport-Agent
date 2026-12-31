"""CHITUBOX .chitubox binary support record reader."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Iterator

MAGIC = 0xAB231243
TAG = 0xEA342389
RECORD_SIZE = 72


def _u32(buf: bytes | bytearray, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _f32(buf: bytes | bytearray, off: int) -> float:
    return struct.unpack_from("<f", buf, off)[0]


@dataclass
class ChituboxLayout:
    ptr_block: int
    mesh_offset: int
    table_delta: int
    record_base: int
    tail: int
    support_ptr: int
    support_base: int
    record_count: int
    record_end: int
    model_geo_start: int
    model_geo_bytes: int


@dataclass
class SupportRecord:
    index: int
    offset: int
    sub: int
    x: float
    y: float
    top_z: float
    x2: float
    y2: float
    bot_z: float
    param_a: float
    param_b: float
    geo_ptr: int
    geo_bytes: int


def locate(buf: bytes | bytearray) -> ChituboxLayout:
    if len(buf) < 32:
        raise ValueError("CHITUBOX buffer too small")
    magic = _u32(buf, 0)
    if magic != MAGIC:
        raise ValueError(f"Unsupported CHITUBOX magic: 0x{magic:08X} (expected 0x{MAGIC:08X})")
    ptr_block = _u32(buf, 12)
    if ptr_block + 16 > len(buf):
        raise ValueError("CHITUBOX pointer block out of range")
    mesh_offset = _u32(buf, ptr_block + 12)
    table_delta = _u32(buf, ptr_block + 8)
    record_base = mesh_offset + table_delta
    tail = record_base + 256
    if tail + 24 > len(buf):
        raise ValueError("CHITUBOX model instance record out of range")
    support_ptr = _u32(buf, tail + 12)
    if support_ptr == 0 or support_ptr == 0xFFFFFFFF or support_ptr + 8 > len(buf):
        raise ValueError("CHITUBOX project has no valid support block")
    record_count = _u32(buf, support_ptr)

    authored = _u32(buf, support_ptr + 4)
    if 0 < authored <= len(buf) - 4 and _u32(buf, authored) == TAG:
        support_base = authored
    else:
        support_base = support_ptr + 436
        if support_base + 4 > len(buf) or _u32(buf, support_base) != TAG:
            raise ValueError("Unsupported CHITUBOX support block layout")

    record_end = support_base + record_count * RECORD_SIZE
    if record_end > len(buf):
        raise ValueError("CHITUBOX support record block exceeds buffer size")
    model_geo_start = _u32(buf, tail + 16)
    model_geo_bytes = _u32(buf, tail + 20)
    if not (record_end <= model_geo_start <= len(buf)):
        raise ValueError("CHITUBOX model geometry pointer out of range")

    return ChituboxLayout(
        ptr_block=ptr_block,
        mesh_offset=mesh_offset,
        table_delta=table_delta,
        record_base=record_base,
        tail=tail,
        support_ptr=support_ptr,
        support_base=support_base,
        record_count=record_count,
        record_end=record_end,
        model_geo_start=model_geo_start,
        model_geo_bytes=model_geo_bytes,
    )


def iter_records(buf: bytes | bytearray, layout: ChituboxLayout) -> Iterator[SupportRecord]:
    for i in range(layout.record_count):
        off = layout.support_base + i * RECORD_SIZE
        if _u32(buf, off) != TAG:
            raise ValueError(f"Bad support tag at record {i} (offset {off})")
        yield SupportRecord(
            index=i,
            offset=off,
            sub=_u32(buf, off + 4),
            x=_f32(buf, off + 8),
            y=_f32(buf, off + 12),
            top_z=_f32(buf, off + 16),
            x2=_f32(buf, off + 20),
            y2=_f32(buf, off + 24),
            bot_z=_f32(buf, off + 28),
            param_a=_f32(buf, off + 32),
            param_b=_f32(buf, off + 36),
            geo_ptr=_u32(buf, off + 40),
            geo_bytes=_u32(buf, off + 44),
        )


def read_records(path: str | Path) -> tuple[ChituboxLayout, list[SupportRecord]]:
    buf = Path(path).read_bytes()
    layout = locate(buf)
    return layout, list(iter_records(buf, layout))
