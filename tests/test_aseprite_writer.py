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
# PACKAGE_DIR must come first: both it and the ComfyUI root contain a nodes.py
for p in (str(COMFYUI_ROOT), str(PACKAGE_DIR)):
    if p in sys.path:
        sys.path.remove(p)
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


def _make_rgb(width=4, height=3, color=(255, 0, 0)):
    """Create an RGB test image (what the save node receives as IMAGE)."""
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :] = color
    return rgb


def _opaque_rgba(rgb):
    """The RGBA frame the node builds from an RGB image without a mask."""
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    return np.dstack([rgb, alpha])


def _rgb_tensor(rgb):
    import torch
    return torch.from_numpy(rgb.astype(np.float32) / 255.0).unsqueeze(0)


class SaveNodeTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.save_mod = _load_module("save_nodes", "save_nodes.py")
        self.node = self.save_mod.PixelGrid_SaveWebPAndAseprite

        # Redirect output into the temp dir
        import folder_paths
        self._orig_output_dir = folder_paths.get_output_directory
        self._orig_save_path = folder_paths.get_save_image_path
        folder_paths.get_output_directory = lambda: self.tmpdir
        folder_paths.get_save_image_path = (
            lambda prefix, out_dir, w=0, h=0: (self.tmpdir, "PixelGrid", 1, "", prefix)
        )
        self._folder_paths = folder_paths

    def tearDown(self):
        self._folder_paths.get_output_directory = self._orig_output_dir
        self._folder_paths.get_save_image_path = self._orig_save_path
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _execute(self, rgbs, **kwargs):
        """Run the node with a list of RGB images; extras go to autogrow slots."""
        batches = [_rgb_tensor(rgb) for rgb in rgbs]
        extra = {f"image_{i}": b for i, b in enumerate(batches[1:])}
        return self.node.execute(
            image=batches[0],
            filename_prefix="PixelGrid",
            extra_images=extra if extra else None,
            **kwargs,
        )

    def _written_files(self):
        return sorted(os.listdir(self.tmpdir))

    def _cel_pixels(self, parsed, frame_idx):
        chunks = parsed["frame_data"][frame_idx]["chunks"]
        cel = chunks[-1]
        return np.frombuffer(cel["pixels"], dtype=np.uint8).reshape(
            cel["height"], cel["width"], 4
        )

    def test_node_contract(self):
        schema = self.node.define_schema()
        self.assertEqual(schema.node_id, "PixelGrid_SaveWebPAndAseprite")
        self.assertEqual(schema.display_name, "Pixel Grid: Save WebP + Aseprite")
        self.assertEqual(schema.category, "Pixel Grid Helpers")
        self.assertTrue(schema.is_output_node)
        input_ids = [i.id for i in schema.inputs]
        for expected in (
            "image", "extra_images", "filename_prefix", "mask",
            "frame_duration_ms", "aap64_palette", "save_as_spritesheet",
        ):
            self.assertIn(expected, input_ids)
        self.assertEqual(len(schema.outputs), 1)
        self.assertEqual(schema.outputs[0].display_name, "hex_palette")
        # V1-compatible interface derived from the schema
        self.assertEqual(list(self.node.RETURN_TYPES), ["STRING"])
        self.assertTrue(self.node.OUTPUT_NODE)
        self.assertEqual(self.node.CATEGORY, "Pixel Grid Helpers")

    def test_single_image_static_webp_and_aap64(self):
        from PIL import Image
        rgb = _make_rgb(4, 3, (255, 0, 0))
        result = self._execute([rgb])

        files = self._written_files()
        self.assertEqual(files, ["PixelGrid_00001_.aseprite", "PixelGrid_00001_.webp"])

        # Static WebP (single frame, not animated)
        with Image.open(os.path.join(self.tmpdir, files[1])) as im:
            self.assertEqual(getattr(im, "n_frames", 1), 1)
            self.assertEqual(im.size, (4, 3))

        # AAP-64 is the default palette, both in the file and the output
        parsed = _parse_aseprite(os.path.join(self.tmpdir, files[0]))
        pal = parsed["frame_data"][0]["chunks"][1]
        self.assertEqual(pal["palette_size"], 64)
        import palette_data
        expected = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) + (255,) for c in palette_data.AAP_64]
        self.assertEqual(pal["colors"], expected)
        self.assertEqual(result[0], ", ".join(palette_data.AAP_64))

        # The cel holds the image with fully opaque alpha
        self.assertEqual(self._cel_pixels(parsed, 0).tobytes(), _opaque_rgba(rgb).tobytes())

        # UI output exposes both files; the aseprite under its own key
        ui = result.ui
        self.assertEqual(ui["images"][0]["filename"], "PixelGrid_00001_.webp")
        self.assertEqual(ui["aseprite"][0]["filename"], "PixelGrid_00001_.aseprite")
        self.assertNotIn("animated", ui)

    def test_multiple_images_become_frames(self):
        red = _make_rgb(4, 3, (255, 0, 0))
        blue = _make_rgb(4, 3, (0, 0, 255))
        green = _make_rgb(4, 3, (0, 255, 0))

        self._execute([red, blue, green], save_as_spritesheet=True)

        parsed = _parse_aseprite(os.path.join(self.tmpdir, "PixelGrid_00001_.aseprite"))
        self.assertEqual(parsed["frames"], 3)
        self.assertEqual(self._cel_pixels(parsed, 0).tobytes(), _opaque_rgba(red).tobytes())
        self.assertEqual(self._cel_pixels(parsed, 1).tobytes(), _opaque_rgba(blue).tobytes())
        self.assertEqual(self._cel_pixels(parsed, 2).tobytes(), _opaque_rgba(green).tobytes())

    def test_extra_image_slots_sort_numerically(self):
        red = _make_rgb(4, 3, (255, 0, 0))
        blue = _make_rgb(4, 3, (0, 0, 255))
        green = _make_rgb(4, 3, (0, 255, 0))

        # Deliberately scrambled insertion order and a two-digit suffix
        self.node.execute(
            image=_rgb_tensor(red),
            filename_prefix="PixelGrid",
            extra_images={"image_10": _rgb_tensor(green), "image_2": _rgb_tensor(blue)},
        )

        parsed = _parse_aseprite(os.path.join(self.tmpdir, "PixelGrid_00001_.aseprite"))
        self.assertEqual(parsed["frames"], 3)
        self.assertEqual(self._cel_pixels(parsed, 1).tobytes(), _opaque_rgba(blue).tobytes())
        self.assertEqual(self._cel_pixels(parsed, 2).tobytes(), _opaque_rgba(green).tobytes())

    def test_batch_items_become_frames(self):
        import torch
        red = _make_rgb(4, 3, (255, 0, 0))
        blue = _make_rgb(4, 3, (0, 0, 255))
        batch = torch.from_numpy(np.stack([red, blue]).astype(np.float32) / 255.0)

        self.node.execute(image=batch, filename_prefix="PixelGrid")

        parsed = _parse_aseprite(os.path.join(self.tmpdir, "PixelGrid_00001_.aseprite"))
        self.assertEqual(parsed["frames"], 2)
        self.assertEqual(self._cel_pixels(parsed, 1).tobytes(), _opaque_rgba(blue).tobytes())

    def test_extracted_palette_when_aap64_off(self):
        rgb = _make_rgb(4, 3, (255, 0, 0))
        rgb[0, 0] = (0, 255, 0)
        rgb[1, 1] = (0, 0, 255)
        rgb[2, 2] = (255, 255, 255)
        result = self._execute([rgb], aap64_palette=False)

        parsed = _parse_aseprite(os.path.join(self.tmpdir, "PixelGrid_00001_.aseprite"))
        pal = parsed["frame_data"][0]["chunks"][1]
        self.assertEqual(pal["palette_size"], 4)
        # Output reflects the extracted palette as lowercase hex
        expected_hex = ", ".join("#{:02x}{:02x}{:02x}".format(*c[:3]) for c in pal["colors"])
        self.assertEqual(result[0], expected_hex)

    def test_spritesheet_concatenates_horizontally(self):
        from PIL import Image
        red = _make_rgb(4, 3, (255, 0, 0))
        blue = _make_rgb(4, 3, (0, 0, 255))

        result = self._execute([red, blue], save_as_spritesheet=True)

        with Image.open(os.path.join(self.tmpdir, "PixelGrid_00001_.webp")) as im:
            self.assertEqual(im.size, (8, 3))
            self.assertEqual(getattr(im, "n_frames", 1), 1)
            pixels = np.array(im.convert("RGBA"))
        expected = np.concatenate([_opaque_rgba(red), _opaque_rgba(blue)], axis=1)
        self.assertEqual(pixels.tobytes(), expected.tobytes())
        self.assertNotIn("animated", result.ui)

    def test_animated_webp(self):
        from PIL import Image
        red = _make_rgb(4, 3, (255, 0, 0))
        blue = _make_rgb(4, 3, (0, 0, 255))
        green = _make_rgb(4, 3, (0, 255, 0))

        result = self._execute([red, blue, green], frame_duration_ms=150)

        with Image.open(os.path.join(self.tmpdir, "PixelGrid_00001_.webp")) as im:
            self.assertEqual(im.n_frames, 3)
            self.assertEqual(im.size, (4, 3))
            durations = []
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
                durations.append(im.info.get("duration"))
            self.assertEqual(durations, [150, 150, 150])
            im.seek(1)
            self.assertEqual(np.array(im.convert("RGBA")).tobytes(), _opaque_rgba(blue).tobytes())
        self.assertIn("animated", result.ui)

    def test_mask_applied_to_frames_in_order(self):
        import torch
        red = _make_rgb(4, 3, (255, 0, 0))
        blue = _make_rgb(4, 3, (0, 0, 255))
        # First frame fully transparent, second fully opaque
        mask = torch.stack([torch.zeros(3, 4), torch.ones(3, 4)])

        self.node.execute(
            image=_rgb_tensor(red), filename_prefix="PixelGrid",
            extra_images={"image_0": _rgb_tensor(blue)}, mask=mask,
        )

        parsed = _parse_aseprite(os.path.join(self.tmpdir, "PixelGrid_00001_.aseprite"))
        px1 = self._cel_pixels(parsed, 0)
        px2 = self._cel_pixels(parsed, 1)
        self.assertTrue((px1[:, :, 3] == 0).all())
        self.assertTrue((px2[:, :, 3] == 255).all())
        # RGB is preserved under the transparent pixels
        self.assertTrue((px1[:, :, 0] == 255).all())


if __name__ == "__main__":
    unittest.main()
