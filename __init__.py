from .nodes import (
    PixelGrid_KMeans,
    PixelGrid_ApplyPalette,
    PixelGrid_MergeSimilar,
    PixelGrid_Analyze,
    PixelGrid_PaletteToImage,
    GridMedianFixer,
    PixelGrid_CreateSolidColorImage
)
from .autofixer import PixelGrid_Autofixer
from .color_names import PixelGrid_HexToNames

NODE_CLASS_MAPPINGS = {
    "PixelGrid_KMeans": PixelGrid_KMeans,
    "PixelGrid_ApplyPalette": PixelGrid_ApplyPalette,
    "PixelGrid_MergeSimilar": PixelGrid_MergeSimilar,
    "PixelGrid_Analyze": PixelGrid_Analyze,
    "PixelGrid_PaletteToImage": PixelGrid_PaletteToImage,
    "GridMedianFixer": GridMedianFixer,
    "PixelGrid_CreateSolidColorImage": PixelGrid_CreateSolidColorImage,
    "PixelGrid_Autofixer": PixelGrid_Autofixer,
    "PixelGrid_HexToNames": PixelGrid_HexToNames,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PixelGrid_KMeans": "Pixel Grid: Quantize (Max Colors)",
    "PixelGrid_ApplyPalette": "Pixel Grid: Enforce Palette",
    "PixelGrid_MergeSimilar": "Pixel Grid: Merge Similar Colors",
    "PixelGrid_Analyze": "Pixel Grid: Analyze Palette",
    "PixelGrid_PaletteToImage": "Pixel Grid: Palette to Image",
    "GridMedianFixer": "Pixel Grid: Median Fixer",
    "PixelGrid_CreateSolidColorImage": "Pixel Grid: Create Solid Color Image",
    "PixelGrid_Autofixer": "Pixel Grid: Autofixer",
    "PixelGrid_HexToNames": "Pixel Grid: HEX to Color Names",
}

WEB_DIRECTORY = "./web"

# V3 nodes are registered through NODE_CLASS_MAPPINGS alongside V1 nodes.
# ComfyUI's loader uses if/elif: when NODE_CLASS_MAPPINGS exists, comfy_entrypoint
# is never called. V3 node classes carry their own V1-compatible interface
# (INPUT_TYPES, RETURN_TYPES, etc. are derived from the schema), so adding the
# class to the mappings is sufficient.
try:
    from .palette_picker import PixelGridPalettePicker
    NODE_CLASS_MAPPINGS["PixelGrid_PalettePicker"] = PixelGridPalettePicker
    NODE_DISPLAY_NAME_MAPPINGS["PixelGrid_PalettePicker"] = "Pixel Grid: Palette Picker"
except ImportError:
    # comfy_api.latest is not available on older ComfyUI versions
    pass

try:
    from .save_nodes import PixelGrid_SaveWebPAndAseprite
    NODE_CLASS_MAPPINGS["PixelGrid_SaveWebPAndAseprite"] = PixelGrid_SaveWebPAndAseprite
    NODE_DISPLAY_NAME_MAPPINGS["PixelGrid_SaveWebPAndAseprite"] = "Pixel Grid: Save WebP + Aseprite"
except ImportError:
    # comfy_api.latest is not available on older ComfyUI versions
    pass

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
