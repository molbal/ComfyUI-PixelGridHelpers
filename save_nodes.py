"""Output node: save images as WebP (spritesheet or animated) and Aseprite format."""

import os

import numpy as np
from PIL import Image

import folder_paths
from comfy_api.latest import io

try:
    from .aseprite_writer import write_aseprite, extract_palette
    from .nodes import hex_to_rgb, rgb_to_hex
    from .palette_data import AAP_64
except ImportError:
    from aseprite_writer import write_aseprite, extract_palette
    from nodes import hex_to_rgb, rgb_to_hex
    from palette_data import AAP_64


def _slot_sort_key(name):
    """Sort autogrow slot names numerically ('image_2' before 'image_10')."""
    suffix = name.rsplit("_", 1)[-1]
    return (0, int(suffix)) if suffix.isdigit() else (1, name)


class PixelGrid_SaveWebPAndAseprite(io.ComfyNode):
    """Saves images as an Aseprite file and a WebP (spritesheet or animated)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PixelGrid_SaveWebPAndAseprite",
            display_name="Pixel Grid: Save WebP + Aseprite",
            category="Pixel Grid Helpers",
            is_output_node=True,
            description=(
                "Saves the images as an Aseprite file with one frame per image "
                "and as a single WebP: a spritesheet with the frames concatenated "
                "horizontally, or an animated WebP. The .aseprite file can be "
                "downloaded from the node after execution."
            ),
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="The first image. Batch items become Aseprite frames.",
                ),
                io.Autogrow.Input(
                    "extra_images",
                    template=io.Autogrow.TemplatePrefix(
                        io.Image.Input(
                            "image",
                            optional=True,
                            tooltip="Additional image. Batch items become frames.",
                        ),
                        prefix="image_",
                        min=1,
                        max=100,
                    ),
                    optional=True,
                    tooltip=(
                        "Additional images, appended as frames after the first "
                        "image's batch. Each connected slot adds its image(s) as frames."
                    ),
                ),
                io.String.Input(
                    "filename_prefix",
                    default="PixelGrid",
                    tooltip="Prefix for the output files.",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Optional mask used as the alpha channel, applied to frames in order.",
                ),
                io.Int.Input(
                    "frame_duration_ms",
                    default=100,
                    min=1,
                    max=65535,
                    optional=True,
                    tooltip="Frame duration in milliseconds for Aseprite frames and the animated WebP.",
                ),
                io.Boolean.Input(
                    "aap64_palette",
                    default=True,
                    optional=True,
                    tooltip=(
                        "Embed the AAP-64 palette in the .aseprite file so it is "
                        "preselected when opened in Aseprite. When off, the palette "
                        "is extracted from the images."
                    ),
                ),
                io.Boolean.Input(
                    "save_as_spritesheet",
                    default=False,
                    optional=True,
                    tooltip=(
                        "When on, the WebP is a single spritesheet with all frames "
                        "concatenated horizontally. When off, the WebP is an "
                        "animated image with one frame per input image."
                    ),
                ),
            ],
            outputs=[
                io.String.Output(
                    display_name="hex_palette",
                    tooltip="The palette embedded in the .aseprite file, as comma-separated HEX colors.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image,
        filename_prefix,
        extra_images=None,
        mask=None,
        frame_duration_ms=100,
        aap64_palette=True,
        save_as_spritesheet=False,
    ) -> io.NodeOutput:
        output_dir = folder_paths.get_output_directory()

        # Frames: the first image's batch, then each extra image slot in order
        tensors = [image]
        if extra_images:
            for name in sorted(extra_images, key=_slot_sort_key):
                tensor = extra_images[name]
                if tensor is not None:
                    tensors.append(tensor)

        frames_rgba = []
        frame_index = 0
        for tensor in tensors:
            for i in range(tensor.shape[0]):
                img_np = tensor[i].cpu().numpy()
                rgb = (np.clip(img_np, 0, 1) * 255).round().astype(np.uint8)

                if mask is not None and frame_index < mask.shape[0]:
                    alpha = (np.clip(mask[frame_index].cpu().numpy(), 0, 1) * 255).round().astype(np.uint8)
                    if alpha.shape != rgb.shape[:2]:
                        alpha = np.array(
                            Image.fromarray(alpha).resize(
                                (rgb.shape[1], rgb.shape[0]), Image.NEAREST
                            )
                        )
                else:
                    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)

                frame_index += 1
                frames_rgba.append(np.dstack([rgb, alpha]))

        full_output_folder, filename, counter, subfolder, _ = (
            folder_paths.get_save_image_path(
                filename_prefix,
                output_dir,
                frames_rgba[0].shape[1],
                frames_rgba[0].shape[0],
            )
        )

        if aap64_palette:
            palette = [hex_to_rgb(c) + (255,) for c in AAP_64]
            hex_palette = ", ".join(AAP_64)
        else:
            palette = extract_palette(frames_rgba)
            hex_palette = ", ".join(rgb_to_hex(c[:3]) for c in palette)

        # Aseprite: all frames in one file
        ase_file = f"{filename}_{counter:05}_.aseprite"
        ase_path = os.path.join(full_output_folder, ase_file)
        write_aseprite(
            ase_path,
            frames_rgba,
            palette=palette,
            frame_duration_ms=frame_duration_ms,
        )

        # WebP: one file, spritesheet or animated
        webp_file = f"{filename}_{counter:05}_.webp"
        webp_path = os.path.join(full_output_folder, webp_file)
        pil_frames = [Image.fromarray(f, "RGBA") for f in frames_rgba]
        if save_as_spritesheet:
            sheet = np.concatenate(frames_rgba, axis=1)
            Image.fromarray(sheet, "RGBA").save(
                webp_path, "WEBP", lossless=True, quality=100, method=6, exact=True
            )
            animated = False
        elif len(pil_frames) == 1:
            pil_frames[0].save(
                webp_path, "WEBP", lossless=True, quality=100, method=6, exact=True
            )
            animated = False
        else:
            pil_frames[0].save(
                webp_path,
                "WEBP",
                save_all=True,
                append_images=pil_frames[1:],
                duration=frame_duration_ms,
                loop=0,
                lossless=True,
                quality=100,
                method=6,
                exact=True,
            )
            animated = True

        ui = {
            "images": [{"filename": webp_file, "subfolder": subfolder, "type": "output"}],
            "aseprite": [{"filename": ase_file, "subfolder": subfolder, "type": "output"}],
        }
        if animated:
            ui["animated"] = (True,)

        return io.NodeOutput(hex_palette, ui=ui)
