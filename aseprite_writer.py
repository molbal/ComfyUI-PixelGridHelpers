"""Minimal Aseprite (.aseprite) binary writer for RGBA sprites.

Implements the subset of the format needed for single-layer sprites:
128-byte header, one layer chunk, one palette chunk, and one compressed
cel chunk per frame. Reference: docs/ase-file-specs.md in the Aseprite
repository.
"""

import struct
import zlib

import numpy as np


def _write_string(s):
    encoded = s.encode("utf-8")
    return struct.pack("<H", len(encoded)) + encoded


def _chunk(chunk_type, data):
    return struct.pack("<IH", len(data) + 6, chunk_type) + data


def _build_layer_chunk(name, width, height, opacity=255):
    data = struct.pack(
        "<HHHHHH",
        3,       # flags: visible | editable
        0,       # type: normal image layer
        0,       # child level
        width,   # default width (ignored by Aseprite)
        height,  # default height (ignored by Aseprite)
        0,       # blend mode: normal
    )
    data += struct.pack("<B", opacity)
    data += b"\x00\x00\x00"
    data += _write_string(name)
    return _chunk(0x2004, data)


def _build_cel_chunk(layer_index, x, y, width, height, rgba_bytes, opacity=255):
    compressed = zlib.compress(rgba_bytes, 9)
    data = struct.pack("<HhhB", layer_index, x, y, opacity)
    data += struct.pack("<H", 2)   # cel type: compressed image
    data += struct.pack("<h", 0)   # z-index
    data += b"\x00" * 5            # reserved
    data += struct.pack("<HH", width, height)
    data += compressed
    return _chunk(0x2005, data)


def _build_palette_chunk(colors):
    n = len(colors)
    data = struct.pack("<III", n, 0, n - 1)
    data += b"\x00" * 8
    for r, g, b, a in colors:
        data += struct.pack("<H", 0)  # flags: no name
        data += struct.pack("<BBBB", r, g, b, a)
    return _chunk(0x2019, data)


def extract_palette(frames):
    """Extract unique RGBA colors from frames, sorted by luminance then RGB."""
    all_pixels = np.concatenate([f.reshape(-1, 4) for f in frames], axis=0)
    unique = np.unique(all_pixels, axis=0)
    # Sort by luminance so the palette reads dark-to-light in Aseprite
    luminance = unique[:, 0] * 0.299 + unique[:, 1] * 0.587 + unique[:, 2] * 0.114
    order = np.lexsort((unique[:, 2], unique[:, 1], unique[:, 0], luminance))
    return [tuple(int(c) for c in unique[i]) for i in order]


def write_aseprite(path, frames, palette=None, frame_duration_ms=100, layer_name="Layer 1"):
    """Write an Aseprite file from a list of RGBA frames.

    Args:
        path: Output file path (.aseprite).
        frames: List of numpy arrays shaped [H, W, 4], dtype uint8.
        palette: List of (r, g, b, a) tuples. Auto-extracted if None.
        frame_duration_ms: Per-frame duration in milliseconds.
        layer_name: Name of the single image layer.
    """
    if not frames:
        raise ValueError("At least one frame is required")

    height, width = frames[0].shape[:2]
    for f in frames:
        if f.shape[:2] != (height, width):
            raise ValueError("All frames must have the same dimensions")
        if f.shape[2] != 4:
            raise ValueError("Frames must be RGBA (4 channels)")

    if palette is None:
        palette = extract_palette(frames)

    # Build frame data (header + chunks) for each frame
    frame_blobs = []
    for frame_idx, frame in enumerate(frames):
        chunks = b""
        chunk_count = 0

        if frame_idx == 0:
            chunks += _build_layer_chunk(layer_name, width, height)
            chunk_count += 1
            chunks += _build_palette_chunk(palette)
            chunk_count += 1

        chunks += _build_cel_chunk(0, 0, 0, width, height, frame.tobytes())
        chunk_count += 1

        frame_size = 16 + len(chunks)
        old_count = chunk_count if chunk_count < 0xFFFF else 0xFFFF
        frame_header = struct.pack(
            "<IHHH", frame_size, 0xF1FA, old_count, frame_duration_ms
        )
        frame_header += b"\x00\x00"
        frame_header += struct.pack("<I", chunk_count)
        frame_blobs.append(frame_header + chunks)

    total_size = 128 + sum(len(b) for b in frame_blobs)

    header = struct.pack(
        "<IHHHHH",
        total_size,
        0xA5E0,       # magic number
        len(frames),  # frame count
        width,
        height,
        32,           # color depth: RGBA
    )
    header += struct.pack("<I", 1)              # flags: layer opacity valid
    header += struct.pack("<H", frame_duration_ms)  # speed (deprecated)
    header += struct.pack("<I", 0)              # reserved
    header += struct.pack("<I", 0)              # reserved
    header += struct.pack("<B", 0)              # transparent index (n/a for RGBA)
    header += b"\x00\x00\x00"                   # reserved
    header += struct.pack("<H", 0)              # color count (0 for RGBA)
    header += struct.pack("<B", 1)              # pixel width ratio
    header += struct.pack("<B", 1)              # pixel height ratio
    header += struct.pack("<hh", 0, 0)          # grid position
    header += struct.pack("<HH", 0, 0)          # grid size
    header += b"\x00" * 84                      # future use

    assert len(header) == 128, f"Header is {len(header)} bytes, expected 128"

    with open(path, "wb") as f:
        f.write(header)
        for blob in frame_blobs:
            f.write(blob)
