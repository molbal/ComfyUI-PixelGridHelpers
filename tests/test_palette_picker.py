import asyncio
import importlib.util
import json
import sys
import unittest
from pathlib import Path

# comfy_api lives in the ComfyUI root; palette_data lives next to this test's parent
COMFYUI_ROOT = Path(__file__).parents[3]
PACKAGE_DIR = Path(__file__).parents[1]
for p in (str(COMFYUI_ROOT), str(PACKAGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

MODULE_PATH = Path(__file__).parents[1] / "palette_picker.py"
SPEC = importlib.util.spec_from_file_location("pixelgrid_palette_picker", MODULE_PATH)
PALETTE_PICKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PALETTE_PICKER)

PALETTE_DATA_PATH = Path(__file__).parents[1] / "palette_data.py"
SPEC_DATA = importlib.util.spec_from_file_location("pixelgrid_palette_data", PALETTE_DATA_PATH)
PALETTE_DATA = importlib.util.module_from_spec(SPEC_DATA)
SPEC_DATA.loader.exec_module(PALETTE_DATA)


class PaletteDataTests(unittest.TestCase):
    def test_aap_64_has_64_colors(self):
        self.assertEqual(len(PALETTE_DATA.AAP_64), 64)

    def test_all_colors_are_valid_hex(self):
        for color in PALETTE_DATA.AAP_64:
            self.assertRegex(color, r"^#[0-9a-f]{6}$")

    def test_no_duplicate_colors(self):
        self.assertEqual(len(set(PALETTE_DATA.AAP_64)), 64)


class PalettePickerTests(unittest.TestCase):
    def setUp(self):
        self.node = PALETTE_PICKER.PixelGridPalettePicker

    def test_node_contract(self):
        schema = self.node.define_schema()
        self.assertEqual(schema.node_id, "PixelGrid_PalettePicker")
        self.assertEqual(schema.display_name, "Pixel Grid: Palette Picker")
        self.assertEqual(schema.category, "Pixel Grid Helpers")
        input_ids = [i.id for i in schema.inputs]
        self.assertIn("positive_prompt", input_ids)
        self.assertIn("selected_colors", input_ids)
        self.assertEqual(len(schema.outputs), 2)

    def test_prompt_appends_dominant_colors(self):
        result = self.node.execute(
            positive_prompt="a pixel art cat",
            selected_colors=json.dumps(["#4a5462", "#333941", "#403353"]),
        )
        self.assertEqual(
            result[0],
            "a pixel art cat Dominant colors: #4a5462, #333941, #403353",
        )
        self.assertEqual(result[1], "#4a5462, #333941, #403353")

    def test_no_prompt_outputs_only_dominant_colors(self):
        result = self.node.execute(
            positive_prompt="",
            selected_colors=json.dumps(["#4a5462", "#333941"]),
        )
        self.assertEqual(result[0], "Dominant colors: #4a5462, #333941")
        self.assertEqual(result[1], "#4a5462, #333941")

    def test_empty_selection_returns_prompt_unchanged(self):
        result = self.node.execute(positive_prompt="a cat", selected_colors="[]")
        self.assertEqual(result[0], "a cat")
        self.assertEqual(result[1], "")

    def test_empty_selection_no_prompt_returns_empty(self):
        result = self.node.execute(positive_prompt="", selected_colors="[]")
        self.assertEqual(result[0], "")
        self.assertEqual(result[1], "")

    def test_invalid_colors_are_filtered(self):
        result = self.node.execute(
            positive_prompt="",
            selected_colors=json.dumps(["#ff0000", "#4a5462", "#00ff00"]),
        )
        self.assertEqual(result[0], "Dominant colors: #4a5462")
        self.assertEqual(result[1], "#4a5462")

    def test_malformed_json_is_tolerated(self):
        result = self.node.execute(positive_prompt="a cat", selected_colors="not json")
        self.assertEqual(result[0], "a cat")
        self.assertEqual(result[1], "")

    def test_none_selected_colors_is_tolerated(self):
        result = self.node.execute(positive_prompt="a cat", selected_colors=None)
        self.assertEqual(result[0], "a cat")
        self.assertEqual(result[1], "")

    def test_selection_order_is_preserved(self):
        colors = ["#423934", "#060608", "#ffffff", "#3b1725"]
        result = self.node.execute(
            positive_prompt="",
            selected_colors=json.dumps(colors),
        )
        self.assertEqual(result[1], "#423934, #060608, #ffffff, #3b1725")

    def test_entrypoint_returns_node(self):
        async def run():
            ext = await PALETTE_PICKER.comfy_entrypoint()
            return await ext.get_node_list()

        nodes = asyncio.run(run())
        self.assertEqual(len(nodes), 1)
        self.assertIs(nodes[0], self.node)


if __name__ == "__main__":
    unittest.main()
