"""Tests for the Aseprite binary writer and the save node."""

import importlib.util
import os
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
import torch

PACKAGE_DIR = Path(__file__).parents[1]
COMFYUI_ROOT = Path(__file__).parents[3]
for p in (str(COMFYUI_ROOT), str(PACKAGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, PACKAGE_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ASE = _load_module("aseprite_writer", "aseprite_writer.py")


def _parse_aseprite(path):
    """Parse an .aseprite file back and return a dict of its structure."""
    with open(path, "rb") as f:
        data = f.read()

    result = {}
    # --- Header (128 bytes) ---
    (file_size, magic, frames, width, height, depth) = struct.unpack(
        "<IHHHHH", data[0:14]
    )
    result["file_size"] = file_size
    result["magic"] = magic
    result["frames"] = frames
    result["width"] = width
    result["height"] = height
    result["depth"] = depth
    result["flags"] = struct.unpack("<I", data[14:18])[0]
    result["actual_file_size"] = len(data)

    # --- Frames ---
    offset = 128
    result["frame_data"] = []
    for _ in range(frames):
        frame_size, frame_magic, old_chunks, duration = struct.unpack(
            "<IHHH", data[offset : offset + 10]
        )
        new_chunks = struct.unpack("<I", data[offset + 12 : offset + 16])[0]
        chunk_count = new_chunks if new_chunks > 0 else old_chunks
        frame_info = {
            "size": frame_size,
            "magic": frame_magic,
            "duration": duration,
            "chunk_count": chunk_count,
            "chunks": [],
        }
        offset += 16
        frame_end = offset + frame_size - 16

        while offset < frame_end:
            chunk_size, chunk_type = struct.unpack(
                "<IH", data[offset : offset + 6]
            )
            chunk_data = data[offset + 6 : offset + chunk_size]
            chunk_info = {"type": chunk_type, "size": chunk_size}

            if chunk_type == 0x2004:  # Layer
                (flags, layer_type, child, w, h, blend) = struct.unpack(
                    "<HHHHHH", chunk_data[0:12]
                )
                opacity = chunk_data[12]
                name_len = struct.unpack("<H", chunk_data[16:18])[0]
                name = chunk_data[18 : 18 + name_len].decode("utf-8")
                chunk_info.update({
                    "flags": flags,
                    "layer_type": layer_type,
                    "opacity": opacity,
                    "blend": blend,
                    "name": name,
                })
            elif chunk_type == 0x2005:  # Cel
                (layer_idx, x, y, opacity) = struct.unpack(
                    "<HhhB", chunk_data[0:7]
                )
                cel_type = struct.unpack("<H", chunk_data[7:9])[0]
                cel_w, cel_h = struct.unpack("<HH", chunk_data[16:20])
                compressed = chunk_data[20:]
                raw = zlib.decompress(compressed)
                chunk_info.update({
                    "layer_index": layer_idx,
                    "x": x,
                    "y": y,
                    "opacity": opacity,
                    "cel_type": cel_type,
                    "width": cel_w,
                    "height": cel_h,
                    "raw_pixel_bytes": len(raw),
                    "pixels": raw,
                })
            elif chunk_type == 0x2019:  # Palette
                (size, first, last) = struct.unpack(
                    "<III", chunk_data[0:12]
                )
                colors = []
                pos = 20
                for _ in range(last - first + 1):
                    entry_flags = struct.unpack("<H", chunk_data[pos : pos + 2])[0]
                    r, g, b, a = struct.unpack(
                        "<BBBB", chunk_data[pos + 2 : pos + 6]
                    )
                    colors.append((r, g, b, a))
                    pos += 6
                    if entry_flags & 1:
                        name_len = struct.unpack(
                            "<H", chunk_data[pos : pos + 2]
                        )[0]
                        pos += 2 + name_len
                chunk_info.update({
                    "palette_size": size,
                    "first": first,
                    "last": last,
                    "colors": colors,
                })

            frame_info["chunks"].append(chunk_info)
            offset += chunk_size

        result["frame_data"].append(frame_info)

    return result


def _make_test_frame(width=4, height=3):
    """Create a small RGBA test frame with known colors."""
    frame = np.zeros((height, width, 4), dtype=np.uint8)
    frame[:, :] = (255, 0, 0, 255)       # red background
    frame[0, 0] = (0, 255, 0, 255)        # green pixel
    frame[1, 1] = (0, 0, 255, 128)        # semi-transparent blue
    frame[2, 2] = (0, 0, 0, 0)            # fully transparent
    return frame


class AsepriteWriterTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _write_and_parse(self, frames, **kwargs):
        path = os.path.join(self.tmpdir, "test.aseprite")
        ASE.write_aseprite(path, frames, **kwargs)
        return _parse_aseprite(path)

    def test_header_fields(self):
        frame = _make_test_frame(4, 3)
        parsed = self._write_and_parse([frame])

        self.assertEqual(parsed["magic"], 0xA5E0)
        self.assertEqual(parsed["frames"], 1)
        self.assertEqual(parsed["width"], 4)
        self.assertEqual(parsed["height"], 3)
        self.assertEqual(parsed["depth"], 32)
        self.assertEqual(parsed["file_size"], parsed["actual_file_size"])

    def test_frame_structure(self):
        frame = _make_test_frame(4, 3)
        parsed = self._write_and_parse([frame], frame_duration_ms=150)

        fd = parsed["frame_data"][0]
        self.assertEqual(fd["magic"], 0xF1FA)
        self.assertEqual(fd["duration"], 150)
        # First frame has layer + palette + cel = 3 chunks
        self.assertEqual(fd["chunk_count"], 3)
        self.assertEqual(len(fd["chunks"]), 3)

    def test_layer_chunk(self):
        frame = _make_test_frame(4, 3)
        parsed = self._write_and_parse([frame], layer_name="Sprite")

        layer = parsed["frame_data"][0]["chunks"][0]
        self.assertEqual(layer["type"], 0x2004)
        self.assertEqual(layer["flags"], 3)  # visible | editable
        self.assertEqual(layer["layer_type"], 0)  # normal
        self.assertEqual(layer["opacity"], 255)
        self.assertEqual(layer["blend"], 0)  # normal
        self.assertEqual(layer["name"], "Sprite")

    def test_cel_chunk_pixel_data(self):
        frame = _make_test_frame(4, 3)
        parsed = self._write_and_parse([frame])

        cel = parsed["frame_data"][0]["chunks"][2]
        self.assertEqual(cel["type"], 0x2005)
        self.assertEqual(cel["layer_index"], 0)
        self.assertEqual(cel["x"], 0)
        self.assertEqual(cel["y"], 0)
        self.assertEqual(cel["opacity"], 255)
        self.assertEqual(cel["cel_type"], 2)  # compressed
        self.assertEqual(cel["width"], 4)
        self.assertEqual(cel["height"], 3)
        # 4*3 pixels * 4 bytes (RGBA) = 48 bytes raw
        self.assertEqual(cel["raw_pixel_bytes"], 48)
        # Verify the decompressed pixels match the input frame
        self.assertEqual(cel["pixels"], frame.tobytes())

    def test_palette_chunk(self):
        frame = _make_test_frame(4, 3)
        parsed = self._write_and_parse([frame])

        pal = parsed["frame_data"][0]["chunks"][1]
        self.assertEqual(pal["type"], 0x2019)
        # The test frame has 4 unique colors
        self.assertEqual(pal["palette_size"], 4)
        self.assertEqual(pal["first"], 0)
        self.assertEqual(pal["last"], 3)
        self.assertEqual(len(pal["colors"]), 4)
        # All colors from the frame should be in the palette
        frame_colors = set()
        for row in frame:
            for px in row:
                frame_colors.add(tuple(int(c) for c in px))
        palette_colors = set(pal["colors"])
        self.assertEqual(frame_colors, palette_colors)

    def test_multi_frame(self):
        frame1 = _make_test_frame(4, 3)
        frame2 = np.zeros((3, 4, 4), dtype=np.uint8)
        frame2[:, :] = (0, 0, 255, 255)

        parsed = self._write_and_parse([frame1, frame2])

        self.assertEqual(parsed["frames"], 2)
        self.assertEqual(len(parsed["frame_data"]), 2)
        # First frame: layer + palette + cel = 3 chunks
        self.assertEqual(parsed["frame_data"][0]["chunk_count"], 3)
        # Second frame: only cel = 1 chunk
        self.assertEqual(parsed["frame_data"][1]["chunk_count"], 1)
        # Second frame's cel should have the blue pixels
        cel2 = parsed["frame_data"][1]["chunks"][0]
        self.assertEqual(cel2["pixels"], frame2.tobytes())

    def test_custom_palette(self):
        frame = _make_test_frame(4, 3)
        custom_palette = [(0, 0, 0, 255), (255, 255, 255, 255)]
        parsed = self._write_and_parse([frame], palette=custom_palette)

        pal = parsed["frame_data"][0]["chunks"][1]
        self.assertEqual(pal["palette_size"], 2)
        self.assertEqual(pal["colors"], custom_palette)

    def test_empty_frames_raises(self):
        with self.assertRaises(ValueError):
            ASE.write_aseprite(os.path.join(self.tmpdir, "empty.aseprite"), [])

    def test_mismatched_dimensions_raises(self):
        f1 = np.zeros((3, 4, 4), dtype=np.uint8)
        f2 = np.zeros((5, 6, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            ASE.write_aseprite(
                os.path.join(self.tmpdir, "mismatch.aseprite"), [f1, f2]
            )

    def test_extract_palette_sorted_by_luminance(self):
        frame = np.array(
            [
                [[255, 255, 255, 255], [0, 0, 0, 255]],
                [[128, 128, 128, 255], [255, 0, 0, 255]],
            ],
            dtype=np.uint8,
        )
        palette = ASE.extract_palette([frame])
        # Black should come before white (sorted by luminance)
        luminances = [c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114 for c in palette]
        self.assertEqual(luminances, sorted(luminances))

    def test_large_image_uses_gpu_path(self):
        # The _flatten_regions_oklab GPU path is in nodes.py, not here.
        # This test verifies the writer handles larger images correctly.
        rng = np.random.RandomState(42)
        frame = rng.randint(0, 256, (64, 64, 4), dtype=np.uint8)
        frame[:, :, 3] = 255
        parsed = self._write_and_parse([frame])
        cel = parsed["frame_data"][0]["chunks"][2]
        self.assertEqual(cel["pixels"], frame.tobytes())
        self.assertEqual(cel["width"], 64)
        self.assertEqual(cel["height"], 64)


class SaveNodeTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_node_contract(self):
        save_mod = _load_module("save_nodes", "save_nodes.py")
        cls = save_mod.PixelGrid_SaveWebPAndAseprite
        self.assertEqual(cls.RETURN_TYPES, ())
        self.assertEqual(cls.FUNCTION, "save_files")
        self.assertTrue(cls.OUTPUT_NODE)
        self.assertEqual(cls.CATEGORY, "Pixel Grid Helpers")
        inputs = cls.INPUT_TYPES()
        self.assertIn("image", inputs["required"])
        self.assertIn("filename_prefix", inputs["required"])
        self.assertIn("mask", inputs["optional"])
        self.assertIn("frame_duration_ms", inputs["optional"])


if __name__ == "__main__":
    unittest.main()
