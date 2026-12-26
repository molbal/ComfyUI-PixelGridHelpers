import json

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

try:
    from .palette_data import AAP_64
except ImportError:
    from palette_data import AAP_64


class PixelGridPalettePicker(io.ComfyNode):
    """Select colors from the AAP-64 palette using a visual color grid."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PixelGrid_PalettePicker",
            display_name="Pixel Grid: Palette Picker",
            category="Pixel Grid Helpers",
            description=(
                "Click colors in the grid to select them. Selected colors are "
                "output as a comma-separated list, and appended to the optional "
                "positive prompt as 'Dominant colors: ...'."
            ),
            inputs=[
                io.String.Input(
                    "positive_prompt",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Optional prompt text. Selected colors are appended as 'Dominant colors: ...'.",
                ),
                io.String.Input(
                    "selected_colors",
                    default="[]",
                    tooltip="JSON list of selected hex colors. Set by the color grid widget.",
                ),
            ],
            outputs=[
                io.String.Output(
                    display_name="prompt",
                    tooltip="Positive prompt with 'Dominant colors: ...' appended.",
                ),
                io.String.Output(
                    display_name="colors",
                    tooltip="Comma-separated list of selected hex colors.",
                ),
            ],
        )

    @classmethod
    def execute(cls, positive_prompt, selected_colors) -> io.NodeOutput:
        try:
            selected = json.loads(selected_colors) if selected_colors else []
        except (json.JSONDecodeError, TypeError):
            selected = []

        # Keep only valid AAP-64 colors, preserving selection order
        valid = set(AAP_64)
        colors = [c for c in selected if isinstance(c, str) and c.lower() in valid]

        colors_str = ", ".join(colors)
        dominant = f"Dominant colors: {colors_str}" if colors else ""

        prompt = (positive_prompt or "").strip()
        if prompt and dominant:
            prompt_out = f"{prompt} {dominant}"
        elif dominant:
            prompt_out = dominant
        else:
            prompt_out = prompt

        return io.NodeOutput(prompt_out, colors_str)


class PixelGridPalettePickerExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [PixelGridPalettePicker]


async def comfy_entrypoint() -> PixelGridPalettePickerExtension:
    return PixelGridPalettePickerExtension()
