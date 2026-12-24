import importlib.util
import unittest
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).parents[1] / "nodes.py"
SPEC = importlib.util.spec_from_file_location("pixelgrid_nodes", MODULE_PATH)
NODES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NODES)


class ApplyPaletteTests(unittest.TestCase):
    def setUp(self):
        self.node = NODES.PixelGrid_ApplyPalette()

    def test_node_contract(self):
        self.assertEqual(self.node.RETURN_TYPES, ("IMAGE", "STRING"))
        self.assertEqual(self.node.RETURN_NAMES, ("quantized_image", "hex_palette_out"))
        self.assertEqual(self.node.CATEGORY, "Pixel Grid Helpers")
        self.assertEqual(self.node.FUNCTION, "apply_palette")

    def test_exact_palette_colors_pass_through(self):
        palette = "#ff0000, #00ff00, #0000ff"
        image = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        ).unsqueeze(0)
        result, out_palette = self.node.apply_palette(image, palette)
        self.assertEqual(out_palette, palette)
        self.assertTrue(torch.allclose(result, image))

    def test_empty_palette_returns_input_unchanged(self):
        image = torch.rand(1, 4, 4, 3)
        result, out_palette = self.node.apply_palette(image, "  ")
        self.assertTrue(torch.equal(result, image))

    def test_perceptually_close_colors_map_to_same_palette_entry(self):
        # Two dark colors that are close in Oklab but would split under RGB euclidean.
        # #141013 (20,16,19) and #1a1519 (26,21,25) are visually near-identical dark purples.
        # With a palette containing #141013 and #242234 (a lighter dark blue-purple),
        # both should map to #141013 under Oklab distance.
        palette = "#141013, #242234"
        pixel_a = torch.tensor([20 / 255, 16 / 255, 19 / 255], dtype=torch.float32)
        pixel_b = torch.tensor([26 / 255, 21 / 255, 25 / 255], dtype=torch.float32)
        image = torch.stack([pixel_a, pixel_b]).view(1, 1, 2, 3)
        result, _ = self.node.apply_palette(image, palette)
        flat = result.reshape(-1, 3)
        self.assertTrue(torch.allclose(flat[0], flat[1]), "Perceptually similar pixels should map to the same palette color")

    def test_output_shape_and_dtype_preserved(self):
        image = torch.rand(2, 8, 8, 3)
        result, _ = self.node.apply_palette(image, "#000000, #ffffff")
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, image.dtype)


if __name__ == "__main__":
    unittest.main()
