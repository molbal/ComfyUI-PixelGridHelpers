import torch
import torch.nn.functional as F
import re

def hex_to_rgb(hex_str):
    hex_str = hex_str.lstrip('#')
    return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _srgb_to_linear(t):
    t = t.clamp(0.0, 1.0)
    return torch.where(
        t <= 0.04045,
        t / 12.92,
        ((t + 0.055) / 1.055) ** 2.4,
    )


def _srgb_to_oklab(t):
    r, g, b = _srgb_to_linear(t).unbind(dim=-1)
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp_min(0) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp_min(0) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp_min(0) ** (1 / 3)
    return torch.stack(
        (
            0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
        ),
        dim=-1,
    )


def _flatten_regions_oklab(img_ok, threshold=0.045):
    """Merge 4-connected pixels within OKLab threshold to a single flat region mean."""
    height, width, _ = img_ok.shape
    n = height * width
    if threshold <= 0.0 or n == 0:
        return img_ok

    if n > 262144:
        cur = img_ok
        inv_2s2 = 0.5 / max(threshold * threshold, 1e-8)
        for _ in range(4):
            padded = F.pad(cur.permute(2, 0, 1).unsqueeze(0), (1, 1, 1, 1), mode="replicate")
            patches = padded.unfold(2, 3, 1).unfold(3, 3, 1).squeeze(0)
            patches = patches.permute(1, 2, 3, 4, 0).reshape(height, width, 9, 3)
            d2 = (patches - cur.unsqueeze(2)).square().sum(dim=-1)
            w = torch.exp(-d2 * inv_2s2)
            cur = (patches * w.unsqueeze(-1)).sum(dim=2) / w.sum(dim=2, keepdim=True)
        return cur

    data = img_ok.detach().cpu().reshape(n, 3).tolist()
    visited = bytearray(n)
    out = [None] * n
    thr2 = threshold * threshold
    seed_thr2 = (threshold * 1.25) ** 2

    for start in range(n):
        if visited[start]:
            continue
        visited[start] = 1
        sL, sA, sB = data[start]
        sumL, sumA, sumB = sL, sA, sB
        comp = [start]
        head = 0
        while head < len(comp):
            idx = comp[head]
            head += 1
            cnt = len(comp)
            mL = sumL / cnt
            mA = sumA / cnt
            mB = sumB / cnt
            y = idx // width
            x = idx - y * width

            neighbors = []
            if x > 0:
                neighbors.append(idx - 1)
            if x + 1 < width:
                neighbors.append(idx + 1)
            if y > 0:
                neighbors.append(idx - width)
            if y + 1 < height:
                neighbors.append(idx + width)

            for nb in neighbors:
                if visited[nb]:
                    continue
                nL, nA, nB = data[nb]
                d_m = (nL - mL) ** 2 + (nA - mA) ** 2 + (nB - mB) ** 2
                d_s = (nL - sL) ** 2 + (nA - sA) ** 2 + (nB - sB) ** 2
                if d_m <= thr2 and d_s <= seed_thr2:
                    visited[nb] = 1
                    comp.append(nb)
                    sumL += nL
                    sumA += nA
                    sumB += nB

        cnt = len(comp)
        avg = (sumL / cnt, sumA / cnt, sumB / cnt)
        for idx in comp:
            out[idx] = avg

    return torch.tensor(out, dtype=img_ok.dtype, device=img_ok.device).reshape(height, width, 3)


def _chroma_gated_oklab_dist(src_ok, pal_ok, chroma_weight=1.0, neutral_bias=1.5):
    """Linear OKLab distance that protects near-neutrals without skewing muted browns."""
    chroma = torch.hypot(src_ok[:, 1], src_ok[:, 2])
    t = ((chroma - 0.015) / 0.045).clamp(0.0, 1.0)
    w_c2 = (1.0 + t * (chroma_weight - 1.0)).square().unsqueeze(1)

    diff = src_ok.unsqueeze(1) - pal_ok.unsqueeze(0)
    d2 = diff[..., 0].square() + w_c2 * (diff[..., 1].square() + diff[..., 2].square())

    if neutral_bias > 0.0:
        pal_c2 = (pal_ok[:, 1].square() + pal_ok[:, 2].square()).unsqueeze(0)
        d2 = d2 + ((1.0 - t) * neutral_bias).unsqueeze(1) * pal_c2
    return torch.sqrt(d2.clamp_min(1e-12))


def _absorb_minor_colors(labels_hw, pal_ok, absorb_distance=0.07, size_ratio=0.25):
    """Merge tiny palette clusters into a much larger nearby used palette color."""
    if absorb_distance <= 0.0 or size_ratio <= 0.0:
        return labels_hw
    k = pal_ok.shape[0]
    counts = torch.bincount(labels_hw.reshape(-1), minlength=k)
    used = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
    if used.numel() <= 1:
        return labels_hw

    order = used[torch.argsort(counts[used], stable=True)]
    remap = torch.arange(k, device=labels_hw.device)
    pal_dist = torch.cdist(pal_ok, pal_ok)
    active_counts = counts.clone()

    for idx_t in order:
        i = int(idx_t.item())
        c_i = int(active_counts[i].item())
        if c_i == 0:
            continue
        candidates = torch.nonzero(active_counts >= c_i / size_ratio, as_tuple=False).squeeze(-1)
        candidates = candidates[candidates != i]
        if candidates.numel() == 0:
            continue
        dists = pal_dist[i, candidates]
        best_pos = int(dists.argmin().item())
        if float(dists[best_pos].item()) <= absorb_distance:
            target = int(candidates[best_pos].item())
            remap[remap == i] = target
            active_counts[target] += c_i
            active_counts[i] = 0

    return remap[labels_hw]


class PixelGrid_CreateSolidColorImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 512, "min": 1, "max": 8192}),
                "height": ("INT", {"default": 512, "min": 1, "max": 8192}),
                "hex_code": ("STRING", {"default": "#FF0000"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "create_image"
    CATEGORY = "Pixel Grid Helpers"

    def create_image(self, width, height, hex_code):
        match = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", hex_code.strip())
        if match is None:
            raise ValueError(
                f"Invalid HEX color {hex_code!r}; use 3 or 6 hexadecimal digits."
            )

        digits = match.group(1)
        if len(digits) == 3:
            digits = "".join(digit * 2 for digit in digits)
        rgb = [int(digits[index:index + 2], 16) for index in (0, 2, 4)]
        color = torch.tensor(rgb, dtype=torch.float32).div_(255).view(1, 1, 1, 3)
        image = color.expand(1, height, width, 3).clone()
        return (image,)

class PixelGrid_KMeans:
    """Node 1: Enforce Max N Colors (K-Means Quantization)"""
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "max_colors": ("INT", {"default": 16, "min": 1, "max": 256}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("quantized_image", "hex_palette")
    FUNCTION = "quantize"
    CATEGORY = "Pixel Grid Helpers"

    def quantize(self, image, max_colors):
        # image: [B, H, W, 3]
        # Flatten: [N, 3]
        pixels = image.reshape(-1, 3)
        
        # Simple K-Means implementation in Torch
        # Initialize centroids randomly from existing pixels
        num_pixels = pixels.shape[0]
        indices = torch.randperm(num_pixels)[:max_colors]
        centroids = pixels[indices]

        for _ in range(10): # 10 iterations is usually enough for pixel art
            # Calculate distances [Pixels, Centroids]
            dists = torch.cdist(pixels, centroids)
            # Assign to nearest
            labels = torch.argmin(dists, dim=1)
            # Update centroids
            new_centroids = []
            for i in range(max_colors):
                mask = (labels == i)
                if mask.any():
                    new_centroids.append(pixels[mask].mean(dim=0))
                else:
                    # If a centroid has no pixels, re-init it random
                    random_idx = torch.randint(0, num_pixels, (1,))
                    new_centroids.append(pixels[random_idx].squeeze())
            centroids = torch.stack(new_centroids)

        # Final assignment
        dists = torch.cdist(pixels, centroids)
        labels = torch.argmin(dists, dim=1)
        
        # Reconstruct
        quantized = centroids[labels].reshape(image.shape)
        
        # Generate Palette String
        # Convert 0-1 float rgb to 0-255 int
        palette_rgb = (centroids * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
        hex_list = [rgb_to_hex(c) for c in palette_rgb]
        hex_string = ", ".join(hex_list)

        return (quantized, hex_string)

class PixelGrid_ApplyPalette:
    """Node 2: Enforce Provided Color Palette"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "hex_palette": ("STRING", {"multiline": True, "default": "#000000, #FFFFFF"}),
            },
            "optional": {
                "region_merge": (
                    "FLOAT",
                    {
                        "default": 0.045,
                        "min": 0.0,
                        "max": 0.15,
                        "step": 0.005,
                        "tooltip": "Flattens connected panels within this OKLab threshold before snapping. 0 disables.",
                    },
                ),
                "chroma_weight": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.5,
                        "max": 3.0,
                        "step": 0.1,
                        "tooltip": "Keep near 1.0 for warm browns; raise slightly (1.2-1.4) only if dark blues desaturate.",
                    },
                ),
                "neutral_bias": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 0.0,
                        "max": 5.0,
                        "step": 0.1,
                        "tooltip": "Prefers lower-chroma palette entries on near-neutral pixels.",
                    },
                ),
                "smoothness": (
                    "FLOAT",
                    {
                        "default": 0.015,
                        "min": 0.0,
                        "max": 0.08,
                        "step": 0.005,
                        "tooltip": "Linear OKLab bonus per agreeing 4-connected neighbor. 4x smoothness is the flip threshold.",
                    },
                ),
                "icm_iters": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 12,
                        "tooltip": "Checkerboard coordinate-descent passes when smoothness > 0.",
                    },
                ),
                "absorb_distance": (
                    "FLOAT",
                    {
                        "default": 0.07,
                        "min": 0.0,
                        "max": 0.20,
                        "step": 0.005,
                        "tooltip": "Absorbs minor competing palette colors (<25% size) within this OKLab distance. 0 disables.",
                    },
                ),
                "preferred_colors": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional subset (e.g. from Palette Picker 'colors' output) favored on near ties.",
                    },
                ),
                "preferred_bias": (
                    "FLOAT",
                    {
                        "default": 0.025,
                        "min": 0.0,
                        "max": 0.08,
                        "step": 0.005,
                        "tooltip": "OKLab distance advantage subtracted for preferred_colors.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("quantized_image", "hex_palette_out")
    FUNCTION = "apply_palette"
    CATEGORY = "Pixel Grid Helpers"

    def apply_palette(
        self,
        image,
        hex_palette,
        region_merge=0.045,
        chroma_weight=1.0,
        neutral_bias=1.5,
        smoothness=0.015,
        icm_iters=4,
        absorb_distance=0.07,
        preferred_colors="",
        preferred_bias=0.025,
    ):
        raw_codes = [x.strip() for x in hex_palette.split(",") if x.strip()]
        if not raw_codes:
            return (image, hex_palette)

        dedup_hex = []
        seen = set()
        for code in raw_codes:
            norm = code.lower() if code.startswith("#") else f"#{code.lower()}"
            if norm not in seen:
                seen.add(norm)
                dedup_hex.append(norm)

        rgb_list = [hex_to_rgb(h) for h in dedup_hex]
        palette = torch.tensor(rgb_list, dtype=torch.float32, device=image.device) / 255.0
        k = palette.shape[0]
        if k == 1:
            result = palette[0].view(1, 1, 1, 3).expand_as(image).clone().to(dtype=image.dtype)
            return (result, dedup_hex[0])

        preferred_set = set()
        if preferred_colors and preferred_colors.strip():
            for code in preferred_colors.split(","):
                c = code.strip().lower()
                if c:
                    preferred_set.add(c if c.startswith("#") else f"#{c}")
        pref_mask = torch.tensor(
            [h in preferred_set for h in dedup_hex],
            dtype=torch.bool,
            device=image.device,
        )

        pal_ok = _srgb_to_oklab(palette)
        batch, height, width, _ = image.shape
        chunk_size = 65536

        if smoothness > 0.0:
            yy, xx = torch.meshgrid(
                torch.arange(height, device=image.device),
                torch.arange(width, device=image.device),
                indexing="ij",
            )
            parity = (yy + xx) & 1

        frame_labels = []
        for b in range(batch):
            img_ok = _srgb_to_oklab(image[b].to(torch.float32))
            if region_merge > 0.0:
                img_ok = _flatten_regions_oklab(img_ok, threshold=region_merge)

            flat_ok = img_ok.reshape(-1, 3)
            num_pixels = flat_ok.shape[0]

            dist_chunks = []
            for start in range(0, num_pixels, chunk_size):
                d = _chroma_gated_oklab_dist(
                    flat_ok[start : start + chunk_size],
                    pal_ok,
                    chroma_weight=chroma_weight,
                    neutral_bias=neutral_bias,
                )
                if pref_mask.any() and preferred_bias > 0.0:
                    d = d - pref_mask.to(d.dtype).unsqueeze(0) * preferred_bias
                dist_chunks.append(d)

            data_dist = torch.cat(dist_chunks, dim=0).view(height, width, k)
            labels_hw = data_dist.argmin(dim=-1)

            if smoothness > 0.0:
                for _ in range(icm_iters):
                    for phase in (0, 1):
                        oh = F.one_hot(labels_hw, num_classes=k).to(torch.float32)
                        agree = torch.zeros_like(oh)
                        agree[1:] += oh[:-1]
                        agree[:-1] += oh[1:]
                        agree[:, 1:] += oh[:, :-1]
                        agree[:, :-1] += oh[:, 1:]
                        proposed = (data_dist - smoothness * agree).argmin(dim=-1)
                        labels_hw = torch.where(parity == phase, proposed, labels_hw)

            if absorb_distance > 0.0:
                labels_hw = _absorb_minor_colors(labels_hw, pal_ok, absorb_distance=absorb_distance)

            frame_labels.append(labels_hw)

        all_labels = torch.stack(frame_labels, dim=0)
        result = palette[all_labels].to(dtype=image.dtype)
        used_indices = torch.unique(all_labels, sorted=True).tolist()
        used_hex = ", ".join(dedup_hex[i] for i in used_indices)
        return (result, used_hex)


class PixelGrid_MergeSimilar:
    """Node 3: Merge Similar Colors by Threshold"""
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "threshold": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("merged_image", "hex_palette")
    FUNCTION = "merge_colors"
    CATEGORY = "Pixel Grid Helpers"

    def merge_colors(self, image, threshold):
        # 1. Get Unique Colors
        pixels = image.reshape(-1, 3)
        unique_colors, inverse_indices = torch.unique(pixels, dim=0, return_inverse=True)
        
        # 2. Greedy Merging
        # We will iterate and merge colors that are close
        final_palette = [] # List of tensors
        
        # We use a mask to track processed colors
        processed = torch.zeros(unique_colors.shape[0], dtype=torch.bool, device=image.device)
        
        for i in range(unique_colors.shape[0]):
            if processed[i]:
                continue
            
            current_color = unique_colors[i]
            
            # Calculate distance to all unprocessed colors
            dists = torch.norm(unique_colors - current_color, dim=1)
            
            # Find close colors (including itself)
            mask = (dists <= threshold) & (~processed)
            
            # Average these colors
            group = unique_colors[mask]
            merged_color = group.mean(dim=0)
            
            final_palette.append(merged_color)
            
            # Mark as processed
            processed = processed | mask
            
            # Update the unique_colors array for the remapping step
            # (We overwrite the original unique colors with the new merged one so mapping works)
            unique_colors[mask] = merged_color

        # 3. Reconstruct
        # inverse_indices points to the original unique_colors table, which we just updated in place
        new_pixels = unique_colors[inverse_indices]
        result = new_pixels.reshape(image.shape)
        
        # 4. Generate Palette String
        palette_tensor = torch.stack(final_palette)
        palette_rgb = (palette_tensor * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
        hex_list = [rgb_to_hex(c) for c in palette_rgb]
        
        return (result, ", ".join(hex_list))

class PixelGrid_Analyze:
    """Node 4: Analyze Color Palette"""
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": { "image": ("IMAGE",), }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("hex_palette",)
    FUNCTION = "analyze"
    CATEGORY = "Pixel Grid Helpers"

    def analyze(self, image):
        pixels = image.reshape(-1, 3)
        unique_colors = torch.unique(pixels, dim=0)
        
        palette_rgb = (unique_colors * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
        hex_list = [rgb_to_hex(c) for c in palette_rgb]
        return (", ".join(hex_list),)

class PixelGrid_PaletteToImage:
    """Node 5: Palette to Image Swatches"""
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": { "hex_palette": ("STRING", {"multiline": True, "default": "#FF0000, #00FF00"}), }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("swatch_image",)
    FUNCTION = "generate"
    CATEGORY = "Pixel Grid Helpers"

    def generate(self, hex_palette):
        hex_codes = [x.strip() for x in hex_palette.split(',') if x.strip()]
        if not hex_codes:
             # Return black 24x24 if empty
             return (torch.zeros((1, 24, 24, 3)),)

        swatches = []
        for h in hex_codes:
            rgb = hex_to_rgb(h)
            # Create [24, 24, 3] tensor
            # Normalize to 0-1
            tensor_color = torch.tensor(rgb, dtype=torch.float32) / 255.0
            patch = tensor_color.view(1, 1, 3).repeat(24, 24, 1)
            swatches.append(patch)
        
        # Stack vertically [H*Count, W, 3]
        full_image = torch.cat(swatches, dim=0)
        # Add batch dim [1, H, W, 3]
        full_image = full_image.unsqueeze(0)
        
        return (full_image,)

# Re-including the previous node requested
class GridMedianFixer:
    """Median-reduce an image using the most coherent pixel-grid phase."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "grid_size": ("INT", {"default": 6, "min": 1, "max": 128}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("downscaled_image", "original_size_image")
    FUNCTION = "process_grid"
    CATEGORY = "Pixel Grid Helpers"

    @staticmethod
    def _phase_downscaled(image, grid_size, y_offset, x_offset):
        batch, height, width, channels = image.shape
        rows = max((height - y_offset) // grid_size, 0)
        columns = max((width - x_offset) // grid_size, 0)
        end_y = y_offset + rows * grid_size
        end_x = x_offset + columns * grid_size
        cropped = image[:, y_offset:end_y, x_offset:end_x, :]

        blocks = cropped.reshape(
            batch, rows, grid_size, columns, grid_size, channels
        ).permute(0, 1, 3, 2, 4, 5)
        blocks = blocks.reshape(
            batch, rows, columns, grid_size * grid_size, channels
        )
        return torch.median(blocks, dim=3).values

    @classmethod
    def _phase_outputs(cls, image, grid_size, y_offset, x_offset):
        downscaled = cls._phase_downscaled(
            image, grid_size, y_offset, x_offset
        )
        upscaled = downscaled.repeat_interleave(grid_size, dim=1).repeat_interleave(
            grid_size, dim=2
        )
        return downscaled, upscaled

    @staticmethod
    def _common_phase_bounds(length, grid_size):
        valid_offsets = [
            offset
            for offset in range(grid_size)
            if length - offset >= grid_size
        ]
        if not valid_offsets:
            return 0, 0

        start = valid_offsets[-1]
        end = min(
            offset + ((length - offset) // grid_size) * grid_size
            for offset in valid_offsets
        )
        return start, end

    @staticmethod
    def _phase_error(
        image,
        grid_size,
        y_offset,
        x_offset,
        score_top,
        score_bottom,
        score_left,
        score_right,
    ):
        batch, _, _, channels = image.shape
        first_row = (score_top - y_offset) // grid_size
        last_row = (score_bottom - 1 - y_offset) // grid_size + 1
        first_column = (score_left - x_offset) // grid_size
        last_column = (score_right - 1 - x_offset) // grid_size + 1

        block_top = y_offset + first_row * grid_size
        block_bottom = y_offset + last_row * grid_size
        block_left = x_offset + first_column * grid_size
        block_right = x_offset + last_column * grid_size
        rows = last_row - first_row
        columns = last_column - first_column
        score_pixels = image[:, block_top:block_bottom, block_left:block_right, :]
        blocks = score_pixels.reshape(
            batch, rows, grid_size, columns, grid_size, channels
        ).permute(0, 1, 3, 2, 4, 5)
        blocks = blocks.reshape(
            batch, rows, columns, grid_size * grid_size, channels
        )
        score_medians = torch.median(blocks, dim=3).values
        aligned_region = score_medians.repeat_interleave(
            grid_size, dim=1
        ).repeat_interleave(grid_size, dim=2)

        local_top = score_top - block_top
        local_left = score_left - block_left
        region_height = score_bottom - score_top
        region_width = score_right - score_left
        aligned_region = aligned_region[
            :, local_top:local_top + region_height,
            local_left:local_left + region_width, :
        ]
        source_region = image[:, score_top:score_bottom, score_left:score_right, :]
        error = source_region.to(torch.float32) - aligned_region.to(torch.float32)
        return error.abs().mean()

    def process_grid(self, image, grid_size):
        if grid_size < 1:
            raise ValueError("grid_size must be at least 1")

        _, height, width, _ = image.shape
        with torch.no_grad():
            if height < grid_size or width < grid_size:
                return self._phase_outputs(image, grid_size, 0, 0)

            score_top, score_bottom = self._common_phase_bounds(height, grid_size)
            score_left, score_right = self._common_phase_bounds(width, grid_size)
            phases = []
            scores = []

            y_offsets = range(min(grid_size, height - grid_size + 1))
            x_offsets = range(min(grid_size, width - grid_size + 1))
            for y_offset in y_offsets:
                for x_offset in x_offsets:
                    score = self._phase_error(
                        image,
                        grid_size,
                        y_offset,
                        x_offset,
                        score_top,
                        score_bottom,
                        score_left,
                        score_right,
                    )
                    phases.append((y_offset, x_offset))
                    scores.append(score)

            best_index = torch.argmin(torch.stack(scores)).item()
            best_y, best_x = phases[best_index]
            return self._phase_outputs(image, grid_size, best_y, best_x)