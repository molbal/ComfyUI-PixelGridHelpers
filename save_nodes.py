"""Output node: save images as lossless WebP and Aseprite format."""

import os

import numpy as np
import torch
from PIL import Image

import folder_paths

try:
    from .aseprite_writer import write_aseprite, extract_palette
except ImportError:
    from aseprite_writer import write_aseprite, extract_palette


class PixelGrid_SaveWebPAndAseprite:
    """Saves images as lossless WebP and Aseprite (.aseprite) files."""

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The image(s) to save. Batch items become Aseprite frames."}),
                "filename_prefix": ("STRING", {
                    "default": "PixelGrid",
                    "tooltip": "Prefix for the output files.",
                }),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask used as the alpha channel for transparency."}),
                "frame_duration_ms": ("INT", {
                    "default": 100,
                    "min": 1,
                    "max": 65535,
                    "tooltip": "Aseprite frame duration in milliseconds.",
                }),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_files"
    OUTPUT_NODE = True
    CATEGORY = "Pixel Grid Helpers"
    DESCRIPTION = (
        "Saves the image as lossless WebP (with alpha from the optional mask) "
        "and as an Aseprite file with one layer, an extracted color palette, "
        "and one frame per batch item."
    )

    def save_files(self, image, filename_prefix, mask=None, frame_duration_ms=100):
        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, _ = (
            folder_paths.get_save_image_path(
                filename_prefix, self.output_dir, image.shape[2], image.shape[1]
            )
        )

        results = []
        batch = image.shape[0]

        # Build RGBA frames from the batch
        frames_rgba = []
        for i in range(batch):
            img_np = image[i].cpu().numpy()
            rgb = (np.clip(img_np, 0, 1) * 255).round().astype(np.uint8)

            if mask is not None and i < mask.shape[0]:
                alpha = (np.clip(mask[i].cpu().numpy(), 0, 1) * 255).round().astype(np.uint8)
                if alpha.shape != rgb.shape[:2]:
                    alpha = np.array(
                        Image.fromarray(alpha).resize(
                            (rgb.shape[1], rgb.shape[0]), Image.NEAREST
                        )
                    )
            else:
                alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)

            rgba = np.dstack([rgb, alpha])
            frames_rgba.append(rgba)

        # Save Aseprite (all batch items as frames in one file)
        ase_file = f"{filename}_{counter:05}_.aseprite"
        ase_path = os.path.join(full_output_folder, ase_file)
        palette = extract_palette(frames_rgba)
        write_aseprite(
            ase_path,
            frames_rgba,
            palette=palette,
            frame_duration_ms=frame_duration_ms,
        )

        # Save WebP (one file per batch item)
        for i, rgba in enumerate(frames_rgba):
            webp_file = f"{filename}_{counter + i:05}_.webp"
            webp_path = os.path.join(full_output_folder, webp_file)
            pil_img = Image.fromarray(rgba, "RGBA")
            pil_img.save(
                webp_path,
                "WEBP",
                lossless=True,
                quality=100,
                method=6,
                exact=True,
            )
            results.append({
                "filename": webp_file,
                "subfolder": subfolder,
                "type": self.type,
            })

        return {"ui": {"images": results}}
