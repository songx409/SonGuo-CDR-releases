"""Generate editable SVG outer contours from a selected artwork capture."""

import argparse
from collections import defaultdict
import math
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON_ROOT = os.path.join(os.path.dirname(ROOT), "BackgroundRemoval", "python")
sys.path.insert(0, PYTHON_ROOT)

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

try:
    import cv2  # Optional in development; the CEP bundle may not include it.
except Exception:  # pragma: no cover - optional dependency
    cv2 = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dpi", type=float, default=300.0)
    parser.add_argument("--doc-width-pt", type=float, default=0.0)
    parser.add_argument("--doc-height-pt", type=float, default=0.0)
    parser.add_argument("--offset-mm", type=float, default=0.0)
    parser.add_argument("--direction", choices=("outside", "inside"), default="outside")
    parser.add_argument("--smooth", type=int, default=3)
    parser.add_argument("--detail", type=int, default=6)
    parser.add_argument("--corner", choices=("round", "sharp"), default="round")
    parser.add_argument("--color", default="#ff0000")
    parser.add_argument("--all-components", type=int, choices=(0, 1), default=0)
    parser.add_argument("--engine", choices=("potrace", "python"), default="potrace")
    return parser.parse_args()


def connected_background_mask(rgba):
    # Use at least int32 here: luminance coefficients (299/587/114) applied
    # to 8-bit channels exceed int16 and otherwise wrap around, making a
    # white canvas look like foreground and producing a rectangle outline.
    rgb = rgba[:, :, :3].astype(np.int32)
    alpha = rgba[:, :, 3]
    height, width = alpha.shape
    border_rgb = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    border_alpha = np.concatenate((alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]), axis=0)
    opaque_border = border_rgb[border_alpha > 32]
    background = np.median(opaque_border, axis=0) if opaque_border.size else np.array((255, 255, 255))
    distance = np.sqrt(np.sum((rgb.astype(np.float32) - background.astype(np.float32)) ** 2, axis=2))
    # Raster logos are very often supplied as an opaque white rectangle. The
    # old rule only removed the border-connected portion of that white field,
    # so light anti-aliased zones could become one large false "object" and
    # the outline followed the picture's background instead of the artwork.
    # Treat neutral near-white pixels as background everywhere. Black/colored
    # marks are retained, while white holes remain holes as expected.
    max_rgb = np.max(rgb, axis=2)
    min_rgb = np.min(rgb, axis=2)
    near_white = (max_rgb >= 220) & ((max_rgb - min_rgb) <= 30)
    candidate = (alpha <= 24) | near_white | (distance <= 64.0)
    # PIL's C-backed flood fill avoids a Python-level BFS over every pixel.
    # Fill each border-connected candidate region using 4-neighbor topology.
    candidate_image = Image.fromarray(np.where(candidate, 255, 0).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(candidate_image)
    border_points = []
    for x in range(width):
        border_points.append((x, 0))
        border_points.append((x, height - 1))
    for y in range(1, max(1, height - 1)):
        border_points.append((0, y))
        border_points.append((width - 1, y))
    for x, y in border_points:
        try:
            if candidate_image.getpixel((x, y)) == 255:
                ImageDraw.floodfill(candidate_image, (x, y), 128, thresh=0)
        except (IndexError, ValueError):
            pass
    # `near_white` is deliberately returned even when enclosed by artwork:
    # it is a background fill, not a solid part of the printed pattern.
    return (np.asarray(candidate_image, dtype=np.uint8) == 128) | near_white | (alpha <= 24)


def build_foreground(image, args):
    rgba = np.asarray(image, dtype=np.uint8)
    # The weighted luminance calculation below must not use int16.  Values
    # such as 255 * 587 overflow int16 and invert the background test.
    rgb = rgba[:, :, :3].astype(np.int32)
    alpha = rgba[:, :, 3]
    max_rgb = np.max(rgb, axis=2)
    min_rgb = np.min(rgb, axis=2)
    luminance = (rgb[:, :, 0] * 299 + rgb[:, :, 1] * 587 + rgb[:, :, 2] * 114) / 1000.0
    chroma = max_rgb - min_rgb

    # SmartContour is meant to follow the printed artwork, not the raster
    # rectangle. For opaque captures (common when Illustrator exports a white
    # placed image), use chroma/contrast to identify actual artwork pixels:
    # saturated colors are foreground; neutral dark pixels are foreground only
    # when the border is a light background. This excludes white and gray
    # canvas areas while retaining red logos and black artwork on white.
    border_rgb = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    border_luminance = (border_rgb[:, 0] * 299 + border_rgb[:, 1] * 587 + border_rgb[:, 2] * 114) / 1000.0
    border_chroma = np.max(border_rgb, axis=1) - np.min(border_rgb, axis=1)
    light_border = float(np.median(border_luminance[border_chroma < 30])) if np.any(border_chroma < 30) else 255.0
    # Use the distance from the sampled background as a second gate.  Chroma
    # alone treats faint red glow/shadow pixels as artwork and pushes the
    # contour outside the real printed edge.  Otsu's split gives a stable
    # threshold for both white-background logos and darker artwork without a
    # new user-facing colour slider.
    background_rgb = np.median(border_rgb, axis=0) if border_rgb.size else np.array((255, 255, 255))
    colour_distance = np.sqrt(np.sum((rgb.astype(np.float32) - background_rgb.astype(np.float32)) ** 2, axis=2))
    colour_distance_threshold = adaptive_distance_threshold(colour_distance, chroma)
    colored = ((chroma >= 18) & (max_rgb >= 30) &
               (colour_distance >= colour_distance_threshold))
    dark_on_light = (chroma < 28) & (luminance < light_border - 35.0) & (light_border >= 180.0)

    # Only trust alpha when the *background* is genuinely transparent.  A
    # placed image exported by Illustrator can contain a few semi-transparent
    # anti-aliased edge pixels while still having an opaque white rectangle;
    # treating every alpha>24 pixel as foreground in that case traces the
    # image frame instead of the printed artwork.
    border_alpha = np.concatenate((alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]), axis=0)
    transparent_border = float(np.median(border_alpha)) < 220.0 or float(np.min(border_alpha)) <= 8.0
    # A few Illustrator versions pass a full application screenshot instead
    # of the selected raster. In that case the dark chrome is classified as
    # ``dark_on_light`` and the contour becomes the screenshot/image frame.
    # Detect a large white artboard and constrain recognition to that region.
    canvas_region = detect_light_canvas_region(rgb, alpha)
    if transparent_border:
        # For a genuinely transparent source, alpha is the authoritative
        # artwork boundary. Colour/chroma gates would discard white
        # highlights and pastel pixels, cutting the contour into the artwork.
        foreground = alpha > 24
    else:
        foreground = colored | dark_on_light
    if canvas_region is not None:
        foreground &= canvas_region

    mask = np.where(foreground, 255, 0).astype(np.uint8)
    mask = remove_selection_guides(mask, rgb)
    mask = remove_contextual_ui_components(mask, rgb)
    # A screen capture can contain Illustrator's previous contour/selection
    # outline.  These strokes often enclose a large area while containing very
    # few foreground pixels, so ranking contours by geometric area would pick
    # the outline instead of the artwork.  Remove such sparse, canvas-spanning
    # components before tracing.
    mask = remove_sparse_spanning_components(mask)
    mask = remove_border_connected_noise(mask)
    smooth = max(0, min(10, int(args.smooth)))
    detail = max(0, min(10, int(args.detail)))
    # Keep the source pixel topology at high detail.  Closing a binary mask
    # before tracing is tempting as a noise cleanup, but it bridges exactly
    # the narrow inward notches the user expects the contour to follow.
    mask = make_outer_silhouette(mask, detail=detail)
    result = Image.fromarray(mask, mode="L")
    # Remove one-pixel raster teeth before tracing.  Median filtering is more
    # predictable than simply blurring a binary mask: it rounds isolated
    # spikes without expanding the silhouette toward the image rectangle.
    # The control is intentionally bounded so thin genuine artwork survives.
    # The 0–10 UI scale is front-loaded: 40% now reaches the old 100%
    # smoothing strength.  Values above 40% receive additional cleanup in the
    # vector stage instead of becoming no-ops.
    effective_smooth = remap_smooth_control(smooth)
    # At high detail the raster topology is authoritative.  Median/Gaussian
    # filtering can close a one-to-three-pixel inward notch before the vector
    # tracer sees it, so leave cleanup to the corner-aware vector stage.
    if effective_smooth > 0.25 and detail < 6:
        median_size = 3 if effective_smooth <= 3 else (5 if effective_smooth <= 7 else 7)
        # At higher detail values only remove isolated one-pixel teeth.  A
        # large median kernel can erase a real concave channel before the
        # vector tracer ever sees it.
        if detail >= 6:
            median_size = 3
        result = result.filter(ImageFilter.MedianFilter(size=median_size))
        radius = 0.12 + effective_smooth * 0.055
        if detail >= 6:
            radius = min(radius, 0.28)
        result = result.filter(ImageFilter.GaussianBlur(radius=radius))
        result = result.point(lambda value: 255 if value >= 128 else 0)
    # Offset is deliberately not applied to the bitmap. Pixel dilation makes
    # concave corners disappear and its physical size changes with DPI. The
    # signed offset is applied to the extracted closed contour in ``main``
    # after path simplification, where it has real geometric meaning.
    return np.asarray(result, dtype=np.uint8) >= 128


def detect_light_canvas_region(rgb, alpha):
    """Return a mask for a large light artboard inside a dark screenshot.

    Illustrator's screenshot capture occasionally includes the whole UI. A
    largest connected near-white region is a reliable artboard cue and keeps
    toolbar/selection colours out of the artwork mask. Normal image files
    either cover the whole frame or have no such region, so this remains a
    conservative no-op outside screenshot-like captures.
    """
    rgb_i = np.asarray(rgb, dtype=np.int32)
    alpha_i = np.asarray(alpha, dtype=np.uint8)
    height, width = alpha_i.shape
    if height < 32 or width < 32:
        return None
    border = np.concatenate((rgb_i[0], rgb_i[-1], rgb_i[:, 0], rgb_i[:, -1]), axis=0)
    border_luma = (border[:, 0] * 299 + border[:, 1] * 587 + border[:, 2] * 114) / 1000.0
    # Only activate for the dark-UI/light-artboard arrangement.
    if float(np.median(border_luma)) > 180.0:
        return None
    mx = rgb_i.max(axis=2); mn = rgb_i.min(axis=2)
    near_white = ((mx >= 220) & ((mx - mn) <= 30) & (alpha_i > 16)).astype(np.uint8)
    total = int(np.count_nonzero(near_white))
    if total < max(5000, int(width * height * 0.03)):
        return None
    if cv2 is not None:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(near_white, 8)
        if count <= 1:
            return None
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[index, cv2.CC_STAT_AREA])
        x = int(stats[index, cv2.CC_STAT_LEFT]); y = int(stats[index, cv2.CC_STAT_TOP])
        w = int(stats[index, cv2.CC_STAT_WIDTH]); h = int(stats[index, cv2.CC_STAT_HEIGHT])
        if area < max(5000, int(width * height * 0.08)):
            return None
        region = (labels == index)
        # Include anti-aliased artwork touching the artboard edge but do not
        # expand into the surrounding dark chrome.
        pad = 2
        region_box = np.zeros_like(region, dtype=np.bool_)
        region_box[max(0, y - pad):min(height, y + h + pad),
                   max(0, x - pad):min(width, x + w + pad)] = True
        return region_box
    # Dependency-free fallback for the bundled CEP runtime (which has no
    # OpenCV): estimate the largest rectangular light region from row/column
    # runs. This is considerably faster than a Python flood fill and matches
    # Illustrator artboards, which are rectangular by construction.
    row_counts = near_white.sum(axis=1)
    col_counts = near_white.sum(axis=0)
    row_active = row_counts >= max(24, int(width * 0.18))
    col_active = col_counts >= max(24, int(height * 0.18))

    def longest_run(values):
        best = None; start = None
        for index, active in enumerate(values.tolist() + [False]):
            if active and start is None:
                start = index
            elif not active and start is not None:
                run = (start, index - 1)
                if best is None or (run[1] - run[0]) > (best[1] - best[0]):
                    best = run
                start = None
        return best

    row_run = longest_run(row_active)
    col_run = longest_run(col_active)
    if row_run is None or col_run is None:
        return None
    y0, y1 = row_run; x0, x1 = col_run
    if (x1 - x0 + 1) * (y1 - y0 + 1) < int(width * height * 0.08):
        return None
    region = np.zeros((height, width), dtype=np.bool_)
    # A rectangular region is sufficient after selecting the largest light
    # artboard; it keeps anti-aliased subject pixels at its edge.
    region[max(0, y0 - 2):min(height, y1 + 3),
           max(0, x0 - 2):min(width, x1 + 3)] = True
    return region


def remove_contextual_ui_components(mask, rgb):
    """Remove Illustrator contextual-toolbar/selection UI leaked by captures.

    ``imageCapture`` normally receives the original placed file, but older
    Illustrator versions can still include the floating contextual toolbar or
    small neutral selection handles. Those regions are compact, almost
    grayscale and sit in the lower strip of a screenshot; real coloured
    artwork is retained. This filter is intentionally conservative and only
    runs when a coloured subject is present elsewhere in the capture.
    """
    foreground = np.asarray(mask, dtype=np.uint8) > 0
    height, width = foreground.shape
    if height < 32 or width < 32 or not np.any(foreground):
        return mask
    rgb_i = np.asarray(rgb, dtype=np.int32)
    chroma = rgb_i.max(axis=2) - rgb_i.min(axis=2)
    coloured_subject = int(np.count_nonzero(foreground & (chroma >= 55)))
    if coloured_subject < max(100, int(width * height * 0.01)):
        return mask
    visited = np.zeros_like(foreground, dtype=np.bool_)
    cleaned = np.asarray(mask, dtype=np.uint8).copy()
    ys, xs = np.nonzero(foreground)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        pixels = []
        min_x = width; min_y = height; max_x = -1; max_y = -1
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            min_x = min(min_x, x); max_x = max(max_x, x)
            min_y = min(min_y, y); max_y = max(max_y, y)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if (0 <= ny < height and 0 <= nx < width and
                        foreground[ny, nx] and not visited[ny, nx]):
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        count = len(pixels)
        box_w = max_x - min_x + 1
        box_h = max_y - min_y + 1
        box_area = max(1, box_w * box_h)
        density = float(count) / float(box_area)
        lower_strip = min_y >= int(height * 0.80)
        toolbar_shape = (lower_strip and 0.18 * width <= box_w <= 0.75 * width and
                         box_h <= max(90, int(height * 0.14)) and density >= 0.45)
        if toolbar_shape:
            pixel_chroma = float(np.mean(chroma[np.asarray([y for y, _ in pixels]),
                                                np.asarray([x for _, x in pixels])]))
            # The contextual toolbar is neutral/gray; a colourful object in
            # the same strip must not be discarded.
            if pixel_chroma < 28.0:
                for y, x in pixels:
                    cleaned[y, x] = 0
    return cleaned


def adaptive_distance_threshold(distance, chroma):
    """Estimate the foreground/background colour split using Otsu's method."""
    values = np.asarray(distance, dtype=np.float32)[np.asarray(chroma) >= 8.0]
    if values.size < 64:
        return 48.0
    values = np.clip(values, 0.0, 442.0)
    histogram, _ = np.histogram(values, bins=443, range=(0.0, 443.0))
    weights = histogram.astype(np.float64)
    total = float(values.size)
    cumulative = np.cumsum(weights)
    cumulative_mean = np.cumsum(weights * np.arange(443, dtype=np.float64))
    mean_total = cumulative_mean[-1] / max(total, 1.0)
    denominator = cumulative * (total - cumulative)
    numerator = (mean_total * cumulative - cumulative_mean) ** 2
    score = np.zeros_like(numerator)
    valid = denominator > 0
    score[valid] = numerator[valid] / denominator[valid]
    threshold = float(np.argmax(score))
    # Do not let a very pale but intentional colour disappear, and do not
    # accept low-level glow as the actual printed boundary.
    return max(36.0, min(128.0, threshold))


def remove_sparse_spanning_components(mask):
    """Remove thin UI/previous-outline strokes when real artwork is present.

    This is intentionally conservative.  A component is considered an
    accidental outline only when it spans a substantial part of the capture,
    has a very low pixel density inside its bounding box, and another compact
    component exists.  Thus a genuine thin line drawing remains untouched when
    it is the only subject.
    """
    foreground = mask > 0
    height, width = foreground.shape
    if height < 8 or width < 8 or not np.any(foreground):
        return mask

    visited = np.zeros_like(foreground, dtype=np.bool_)
    components = []
    ys, xs = np.nonzero(foreground)
    # Four-neighbor connectivity keeps separate logo strokes distinct while
    # still grouping normal raster regions.
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        stack = [(start_y, start_x)]
        visited[start_y, start_x] = True
        pixels = []
        min_x = width; min_y = height; max_x = -1; max_y = -1
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            min_x = min(min_x, x); max_x = max(max_x, x)
            min_y = min(min_y, y); max_y = max(max_y, y)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and foreground[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        area = len(pixels)
        box_area = max(1, (max_x - min_x + 1) * (max_y - min_y + 1))
        components.append({
            "pixels": pixels,
            "count": area,
            "density": float(area) / float(box_area),
            "box": (min_x, min_y, max_x, max_y),
        })

    compact = [item for item in components if item["count"] >= 20 and item["density"] >= 0.08]
    if not compact:
        return mask

    cleaned = mask.copy()
    for item in components:
        min_x, min_y, max_x, max_y = item["box"]
        span_x = float(max_x - min_x + 1) / float(width)
        span_y = float(max_y - min_y + 1) / float(height)
        sparse_outline = (item["density"] < 0.045 and
                          (span_x >= 0.55 or span_y >= 0.55) and
                          item["count"] <= max(30000, int(sum(c["count"] for c in compact) * 0.45)))
        if sparse_outline:
            for y, x in item["pixels"]:
                cleaned[y, x] = 0
    return cleaned


def remove_selection_guides(mask, rgb):
    """Drop Illustrator selection/guide strokes accidentally present in a capture.

    Selection overlays are usually saturated blue (roughly #4f7fff) and old
    contour previews are often light orange (roughly #f39f7d).  They are very
    thin lines that run from a raster edge into the canvas.  Real artwork can
    also be blue/orange, so this is deliberately conservative: only overlay
    pixels connected to an image border are removed.  Interior artwork remains.
    """
    if mask.size == 0:
        return mask
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    # Include anti-aliased blue overlay pixels blended with the white canvas.
    # Their blue channel remains close to 255 even when the channel
    # difference is small (for example 204,218,255), so a strict hue test
    # leaves dotted fragments of the selection X in the mask.
    blue = (((b > 150) & (b > r + 45) & (b > g + 20) & (g > 70)) |
            ((b >= 245) & (b - r >= 8) & (b - g >= 3) & (r >= 90)))
    # Selection handles/X lines use Illustrator's vivid #4f80ff overlay,
    # which is substantially brighter than the blue artwork itself.  Keep a
    # narrow tone mask for guide removal so the guide can still be removed
    # when it crosses or touches the real blue artwork component.
    # Selection X/handles are not always the exact #4f80ff tone.  On a
    # screenshot they are anti-aliased into the white canvas, so use a
    # broader blue-dominant range and let the component geometry decide
    # whether it is a UI stroke.  This prevents a blue artwork fill from
    # being removed while reliably dropping the diagonal selection guides.
    blue_overlay_tone = ((b >= 180) &
                         ((b.astype(np.int32) - r.astype(np.int32)) >= 45) &
                         ((b.astype(np.int32) - g.astype(np.int32)) >= 20) &
                         (g >= 55))
    # Illustrator's orange path preview is close to #f39f7d.  Do not remove
    # every orange pixel: orange is a valid artwork colour.  The overlay is
    # distinguishable by being a *light* orange (high red, medium green/blue,
    # relatively high luminance) and by forming a sparse stroke.  Dark/saturated
    # orange artwork therefore remains in the foreground mask.
    orange = ((r >= 220) & (g >= 90) & (b >= 70) &
              ((r - b) >= 20) & ((r - g) >= 10))
    orange_overlay_tone = orange & (g >= 115) & (b >= 92) & ((r.astype(np.int32) + g.astype(np.int32) + b.astype(np.int32)) >= 500)
    blue_guide = blue_overlay_tone & (mask > 0)
    orange_guide = orange_overlay_tone & (mask > 0)
    # Illustrator's red selection/old contour stroke is usually #ff4f4f and
    # can be connected to the actual red artwork through anti-aliasing.  It
    # must be treated separately from valid dark-red artwork.  The tone mask
    # is intentionally narrow and only activated when a substantial darker
    # artwork core is present.
    red_overlay_tone = ((r >= 245) & (g >= 42) & (g <= 115) &
                        (b >= 42) & (b <= 125) &
                        (np.abs(g.astype(np.int32) - b.astype(np.int32)) <= 28))
    # Red artwork and red preview strokes are too similar after screen
    # compositing to classify safely at the pixel level.  Leave red pixels to
    # the colour/content segmentation; only the geometric component filter is
    # used for blue/orange UI guides.
    red_guide = np.zeros_like(mask, dtype=np.bool_)
    guide = blue_guide | orange_guide | red_guide
    if not np.any(guide):
        return mask

    # Illustrator's selection X and contour preview are UI overlays, not
    # artwork.  They are rendered with very distinctive colors (#4f80ff and
    # #f39f7d) and are much sparser than normal filled artwork.  Remove their
    # pixels directly instead of requiring perfect 4-neighbor connectivity:
    # anti-aliased diagonal strokes contain one-pixel gaps, which made the old
    # border flood-fill leave the X behind and the contour tracer selected it.
    cleaned = mask.copy()

    strong_art_present = bool(np.count_nonzero(
        (((r.astype(np.int32) - g.astype(np.int32) > 55) &
          (r.astype(np.int32) - b.astype(np.int32) > 55) & (r < 245)) |
         ((np.max(rgb, axis=2) - np.min(rgb, axis=2) > 80) &
          ((r.astype(np.int32) + g.astype(np.int32) + b.astype(np.int32)) < 650))) &
        (mask > 0)
    ) >= 20)

    def remove_line_like_components(candidate, allow_interior_sparse=False):
        """Remove UI strokes, preserving compact artwork of the same hue."""
        if not np.any(candidate):
            return
        height, width = candidate.shape
        visited = np.zeros_like(candidate, dtype=np.bool_)
        ys0, xs0 = np.nonzero(candidate)
        for start_y, start_x in zip(ys0.tolist(), xs0.tolist()):
            if visited[start_y, start_x]:
                continue
            stack = [(start_y, start_x)]
            visited[start_y, start_x] = True
            pixels = []
            min_x = width; min_y = height; max_x = -1; max_y = -1
            while stack:
                y, x = stack.pop()
                pixels.append((y, x))
                min_x = min(min_x, x); max_x = max(max_x, x)
                min_y = min(min_y, y); max_y = max(max_y, y)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if (0 <= ny < height and 0 <= nx < width and
                                candidate[ny, nx] and not visited[ny, nx]):
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            count = len(pixels)
            span_x = float(max_x - min_x + 1) / float(max(1, width))
            span_y = float(max_y - min_y + 1) / float(max(1, height))
            box_area = max(1, (max_x - min_x + 1) * (max_y - min_y + 1))
            density = float(count) / float(box_area)
            touches_border = (min_x <= 1 or min_y <= 1 or
                              max_x >= width - 2 or max_y >= height - 2)
            long_thin = ((span_x >= 0.45 or span_y >= 0.45) and density < 0.18)
            # A one-pixel Illustrator guide can have density≈1 because its
            # bounding box is itself only one pixel thick.  Treat very high
            # aspect-ratio strokes as line-like too; this catches old orange
            # preview rectangles and selection X lines without classifying a
            # compact filled colour region as a guide.
            aspect = float(max(max_x - min_x + 1, max_y - min_y + 1)) / float(max(1, min(max_x - min_x + 1, max_y - min_y + 1)))
            geometric_line = ((span_x >= 0.25 or span_y >= 0.25) and aspect >= 8.0)
            tiny = count <= max(8, int(width * height * 0.00008))
            # Selection X/edge guides normally touch the capture border and
            # are long and thin.  Compact blue/orange artwork does not meet
            # this condition, so it remains in the foreground mask.
            pale_overlay_fragment = ((density < 0.22 or geometric_line) and
                                     count <= max(1200, int(width * height * 0.08)))
            should_remove = ((touches_border and (long_thin or geometric_line or tiny)) or
                             (allow_interior_sparse and (long_thin or geometric_line)) or
                             (strong_art_present and pale_overlay_fragment))
            if should_remove:
                for y, x in pixels:
                    cleaned[y, x] = 0

    # Blue artwork must be preserved. Only border-connected, line-like blue
    # components are Illustrator selection guides.
    remove_line_like_components(blue_guide, allow_interior_sparse=False)
    # Orange preview lines can be inside the crop, so permit removal of an
    # interior component only when it is demonstrably sparse and spans a large
    # part of the capture.
    remove_line_like_components(orange_guide, allow_interior_sparse=True)
    # Do not delete red pixels directly: a valid bright-red artwork edge can
    # have the same RGB range as Illustrator's old preview stroke.  The
    # component pass above removes red strokes only when they are geometrically
    # long/thin; keeping the remaining pixels preserves disconnected lobes of
    # a real logo instead of reducing the result to one lobe.

    # Pale orange pixels can overlap the real red artwork and therefore are
    # not safely removable by a simple hue test alone.  Keep orange pixels
    # inside the compact, strongly-coloured artwork bounds, but discard them
    # outside that bounds where Illustrator's old contour preview is drawn.
    strong_art = ((r.astype(np.int32) - g.astype(np.int32) > 55) &
                  (r.astype(np.int32) - b.astype(np.int32) > 55) &
                  (r < 245)) | ((np.max(rgb, axis=2) - np.min(rgb, axis=2) > 80) &
                                 ((r.astype(np.int32) + g.astype(np.int32) + b.astype(np.int32)) < 650))
    ys, xs = np.where(strong_art & (mask > 0))
    if len(xs) >= 20:
        margin = max(8, int(round(min(mask.shape) * 0.04)))
        x0 = max(0, int(xs.min()) - margin); x1 = min(mask.shape[1] - 1, int(xs.max()) + margin)
        y0 = max(0, int(ys.min()) - margin); y1 = min(mask.shape[0] - 1, int(ys.max()) + margin)
        outside_art = np.ones(mask.shape, dtype=np.bool_)
        outside_art[y0:y1 + 1, x0:x1 + 1] = False
        # Only discard pale orange pixels outside the compact artwork bounds;
        # strong orange artwork remains untouched.
        cleaned[orange_overlay_tone & outside_art & (cleaned > 0)] = 0
    return cleaned


def remove_border_connected_noise(mask):
    """Remove oversized foreground regions that are connected to the capture edge.

    A normal Illustrator imageCapture is cropped to the selected artwork. If
    an accidental screen/selection overlay leaks into the PNG, however, UI
    panels or an old outline can form a foreground region connected to an
    edge. Keep edge-touching artwork when it is the only meaningful region;
    remove it only when a sizeable interior region is also present.
    """
    height, width = mask.shape
    if height < 4 or width < 4:
        return mask
    foreground = mask > 0
    total = int(np.count_nonzero(foreground))
    if total == 0:
        return mask

    marker = Image.fromarray(np.where(foreground, 255, 0).astype(np.uint8), mode="L")
    border_points = []
    for x in range(width):
        border_points.append((x, 0)); border_points.append((x, height - 1))
    for y in range(1, max(1, height - 1)):
        border_points.append((0, y)); border_points.append((width - 1, y))
    for x, y in border_points:
        try:
            if marker.getpixel((x, y)) == 255:
                ImageDraw.floodfill(marker, (x, y), 128, thresh=0)
        except (IndexError, ValueError):
            pass

    border_region = np.asarray(marker, dtype=np.uint8) == 128
    border_count = int(np.count_nonzero(border_region))
    interior_count = total - border_count
    # Only treat the edge-connected region as a leak when it dominates the
    # capture and there is still a real interior subject to preserve.
    if interior_count >= max(64, int(total * 0.05)) and border_count >= int(total * 0.20):
        cleaned = mask.copy()
        cleaned[border_region] = 0
        return cleaned
    return mask


def component_outer_loops(mask):
    """Trace each 4-connected foreground component independently.

    The previous implementation traced one global edge graph.  When two
    separate raster regions met at a corner, that graph had multiple outgoing
    edges at the same vertex and could jump from one region to another,
    creating a large synthetic polygon around the whole image.  Labelling the
    components first makes those accidental joins impossible.
    """
    foreground = np.asarray(mask, dtype=np.bool_)
    height, width = foreground.shape
    if height == 0 or width == 0 or not np.any(foreground):
        return []

    visited = np.zeros_like(foreground, dtype=np.bool_)
    ys, xs = np.nonzero(foreground)
    components = []
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        stack = [(start_y, start_x)]
        visited[start_y, start_x] = True
        pixels = []
        min_x = width; min_y = height; max_x = -1; max_y = -1
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            min_x = min(min_x, x); max_x = max(max_x, x)
            min_y = min(min_y, y); max_y = max(max_y, y)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if (0 <= ny < height and 0 <= nx < width and
                        foreground[ny, nx] and not visited[ny, nx]):
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        count = len(pixels)
        box_area = max(1, (max_x - min_x + 1) * (max_y - min_y + 1))
        components.append((count, float(count) / float(box_area), pixels,
                           (min_x, min_y, max_x, max_y)))

    if not components:
        return []
    largest = max(item[0] for item in components)
    # Tiny anti-aliased remnants and UI strokes are not useful contours.  The
    # threshold is adaptive so small genuine details survive on normal artwork
    # while the sparse orange/blue guide fragments in a screen capture drop
    # out when a dense coloured subject is present.
    min_count = max(16, int(round(largest * 0.035)))
    selected = []
    for count, density, pixels, box in components:
        if count < min_count:
            continue
        selected.append((count, pixels))

    loops = []
    for count, pixels in selected:
        component_mask = np.zeros_like(foreground, dtype=np.bool_)
        for y, x in pixels:
            component_mask[y, x] = True
        local_loops = edge_loops(boundary_edges(component_mask))
        if not local_loops:
            continue
        # One filled component can contain holes; for an outer contour feature
        # only keep its largest boundary.
        local_loops.sort(key=lambda value: abs(polygon_area(value)), reverse=True)
        loops.append(local_loops[0])
    loops.sort(key=lambda value: abs(polygon_area(value)), reverse=True)
    return loops


def make_outer_silhouette(mask, detail=6):
    """Merge nearby colour islands and fill only enclosed holes."""
    binary = np.asarray(mask, dtype=np.uint8) > 0
    if not np.any(binary):
        return mask
    height, width = binary.shape
    # A small closing removes isolated pixel noise, but it must be disabled at
    # high detail.  MaxFilter+MinFilter changes topology: a one/two-pixel
    # inward notch becomes a solid bridge, so the later contour can no longer
    # recover the original concave corner.
    detail = max(0, min(10, int(detail)))
    if detail >= 5:
        return np.where(binary, 255, 0).astype(np.uint8)
    radius = 1 if detail >= 5 else max(1, min(2, int(round(min(height, width) * 0.002))))
    # Keep the bundled engine dependency-free.  SciPy is not shipped with the
    # CEP runtime, so use Pillow's native 3x3 morphology instead of importing
    # scipy.ndimage.  Repeating MaxFilter then MinFilter is equivalent to a
    # small binary closing and works on every supported installation.
    work_image = Image.fromarray(np.where(binary, 255, 0).astype(np.uint8), mode="L")
    for _ in range(radius):
        work_image = work_image.filter(ImageFilter.MaxFilter(3))
    for _ in range(radius):
        work_image = work_image.filter(ImageFilter.MinFilter(3))
    work = np.asarray(work_image, dtype=np.uint8) >= 128
    # Fill enclosed white gaps inside the coloured mark, but leave all
    # background connected to the raster edge untouched.  This is a small
    # flood-fill over background pixels and avoids scipy.ndimage entirely.
    background = ~work
    reachable = np.zeros_like(background, dtype=np.bool_)
    stack = []
    for x in range(width):
        if background[0, x]: stack.append((0, x))
        if height > 1 and background[height - 1, x]: stack.append((height - 1, x))
    for y in range(1, max(1, height - 1)):
        if background[y, 0]: stack.append((y, 0))
        if width > 1 and background[y, width - 1]: stack.append((y, width - 1))
    while stack:
        y, x = stack.pop()
        if reachable[y, x] or not background[y, x]:
            continue
        reachable[y, x] = True
        if y > 0: stack.append((y - 1, x))
        if y + 1 < height: stack.append((y + 1, x))
        if x > 0: stack.append((y, x - 1))
        if x + 1 < width: stack.append((y, x + 1))
    work = work | (background & ~reachable)
    return np.where(work, 255, 0).astype(np.uint8)


def boundary_edges(mask):
    height, width = mask.shape
    edges = []
    # Only visit foreground boundary pixels; this is substantially faster on
    # captures whose artwork occupies a small fraction of the canvas.
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if y == 0 or not mask[y - 1, x]:
            edges.append(((x, y), (x + 1, y)))
        if x == width - 1 or not mask[y, x + 1]:
            edges.append(((x + 1, y), (x + 1, y + 1)))
        if y == height - 1 or not mask[y + 1, x]:
            edges.append(((x + 1, y + 1), (x, y + 1)))
        if x == 0 or not mask[y, x - 1]:
            edges.append(((x, y + 1), (x, y)))
    return edges


def edge_loops(edges):
    outgoing = defaultdict(list)
    for index, (start, end) in enumerate(edges):
        outgoing[start].append((index, end))
    unused = set(range(len(edges)))
    loops = []
    while unused:
        first = next(iter(unused))
        start, current = edges[first]
        unused.remove(first)
        points = [start, current]
        guard = 0
        while current != start and guard <= len(edges):
            choices = outgoing.get(current, [])
            next_edge = None
            for index, endpoint in choices:
                if index in unused:
                    next_edge = (index, endpoint)
                    break
            if next_edge is None:
                break
            unused.remove(next_edge[0])
            current = next_edge[1]
            points.append(current)
            guard += 1
        if len(points) > 8 and points[-1] == points[0]:
            loops.append(points[:-1])
    return loops


def polygon_area(points):
    return 0.5 * sum(
        points[i][0] * points[(i + 1) % len(points)][1]
        - points[(i + 1) % len(points)][0] * points[i][1]
        for i in range(len(points))
    )


def loop_bounds(points):
    """Return the pixel-space bounding box of a closed loop."""
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def line_intersection(a, b, c, d):
    """Intersection of two infinite 2D lines, or None when parallel."""
    ax, ay = a; bx, by = b; cx, cy = c; dx, dy = d
    r_x = bx - ax; r_y = by - ay
    s_x = dx - cx; s_y = dy - cy
    denominator = r_x * s_y - r_y * s_x
    if abs(denominator) < 1e-8:
        return None
    t = ((cx - ax) * s_y - (cy - ay) * s_x) / denominator
    return (ax + t * r_x, ay + t * r_y)


def offset_closed_polygon(points, distance, corner="round"):
    """Offset a closed contour in pixel space, not by raster dilation.

    The input loop is the measured artwork boundary. Each edge is translated
    along its outward normal and adjacent translated edges are intersected at
    the vertex. This preserves the original scale (mm -> pixels happens once
    at the caller), keeps inward notches geometrically meaningful, and avoids
    the MaxFilter/MinFilter artefacts that previously made the offset look
    like a stretched image frame.
    """
    if abs(float(distance)) < 0.01 or len(points) < 3:
        return list(points)
    pts = [(float(x), float(y)) for x, y in points]
    area = polygon_area(pts)
    if abs(area) < 1e-6:
        return pts
    orientation = 1.0 if area >= 0.0 else -1.0
    signed = float(distance)
    n = len(pts)
    edge_data = []
    for i in range(n):
        a = pts[i]; b = pts[(i + 1) % n]
        dx = b[0] - a[0]; dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            edge_data.append(None)
            continue
        # For the screen-coordinate winding used here, a positive-area loop
        # runs clockwise and its right normal points outward.
        nx = orientation * (dy / length)
        ny = orientation * (-dx / length)
        shift = signed
        edge_data.append(((a[0] + nx * shift, a[1] + ny * shift),
                          (b[0] + nx * shift, b[1] + ny * shift),
                          (nx, ny)))
    result = []
    miter_limit = max(4.0, min(12.0, abs(signed) * 6.0 + 4.0))
    for i, vertex in enumerate(pts):
        prev_edge = edge_data[(i - 1) % n]
        next_edge = edge_data[i]
        if prev_edge is None or next_edge is None:
            result.append(vertex)
            continue
        intersection = line_intersection(prev_edge[0], prev_edge[1],
                                          next_edge[0], next_edge[1])
        if intersection is None:
            result.append(((prev_edge[1][0] + next_edge[0][0]) * 0.5,
                           (prev_edge[1][1] + next_edge[0][1]) * 0.5))
            continue
        # Very acute corners can generate an unbounded miter. Clamp those
        # joins to a sane limit; regular corners retain the exact offset-line
        # intersection and therefore the requested physical offset.
        if abs(signed) > 0.01:
            distance_from_vertex = math.hypot(intersection[0] - vertex[0],
                                              intersection[1] - vertex[1])
            if distance_from_vertex > abs(signed) * miter_limit:
                q1 = prev_edge[1]; q2 = next_edge[0]
                result.append(((q1[0] + q2[0]) * 0.5,
                               (q1[1] + q2[1]) * 0.5))
                continue
        result.append(intersection)
    # Remove duplicate/near-duplicate vertices introduced by tiny raster
    # segments, while preserving the loop's concave anchors.
    compact = []
    min_step = max(0.15, min(1.0, abs(signed) * 0.02))
    for point in result:
        if not compact or math.hypot(point[0] - compact[-1][0], point[1] - compact[-1][1]) >= min_step:
            compact.append(point)
    if len(compact) > 2 and math.hypot(compact[0][0] - compact[-1][0], compact[0][1] - compact[-1][1]) < min_step:
        compact.pop()
    return compact if len(compact) >= 3 else result


def apply_path_offset(loops, args):
    """Apply the requested mm offset after content contours are extracted."""
    # ``dpi`` is the rasterization density, not necessarily the displayed
    # document density. For linked/embedded originals Illustrator can send a
    # 3000px image displayed at 30mm, so using 300dpi would make a 1mm offset
    # land at the wrong physical size. Prefer the actual document bounds and
    # source pixel dimensions to derive pixels-per-point.
    if float(getattr(args, "doc_width_pt", 0.0)) > 0 and float(getattr(args, "doc_height_pt", 0.0)) > 0:
        source_width = max(1.0, max(point[0] for loop in loops for point in loop) -
                           min(point[0] for loop in loops for point in loop))
        source_height = max(1.0, max(point[1] for loop in loops for point in loop) -
                            min(point[1] for loop in loops for point in loop))
        # The loop coordinates are source-image pixels, but their bounds do
        # not include transparent margins. Use the full source image
        # dimensions supplied by ``main`` when available.
        image_width = max(source_width, float(getattr(args, "image_width_px", 0.0) or 0.0))
        image_height = max(source_height, float(getattr(args, "image_height_px", 0.0) or 0.0))
        px_per_pt_x = image_width / max(0.1, float(args.doc_width_pt))
        px_per_pt_y = image_height / max(0.1, float(args.doc_height_pt))
        effective_dpi = max(72.0, min(2400.0, ((px_per_pt_x + px_per_pt_y) * 0.5) * 72.0))
    else:
        effective_dpi = max(float(args.dpi), 72.0)
    offset = abs(float(args.offset_mm)) * effective_dpi / 25.4
    if args.direction == "inside":
        offset = -offset
    offset = max(-80.0, min(80.0, offset))
    if abs(offset) < 0.01:
        return loops
    output = []
    detail = max(0, min(10, int(args.detail)))
    smooth = max(0, min(10, int(args.smooth)))
    # Offset the fitted contour rather than every one-pixel staircase sample.
    # Keep the tolerance small at high detail so concave artwork remains
    # attached while still avoiding thousands of unstable offset joins.
    fit_epsilon = 0.55 + (10.0 - float(detail)) * 0.16 + float(smooth) * 0.04
    for loop in loops:
        fitted = simplify_closed(loop, fit_epsilon) if len(loop) > 12 else loop
        shifted = offset_closed_polygon(fitted, offset, getattr(args, "corner", "round"))
        if len(shifted) < 3 or abs(polygon_area(shifted)) < 4.0:
            continue
        output.append(shifted)
    return output


def bbox_contains(outer, inner, margin=0.0):
    return (outer[0] <= inner[0] + margin and
            outer[1] <= inner[1] + margin and
            outer[2] >= inner[2] - margin and
            outer[3] >= inner[3] - margin)


def collapse_enclosed_component_loops(loops):
    """Avoid outputting inner blocks when a sparse outer artwork ring exists.

    Some logos are rasterized as one thin outer ring plus several disconnected
    filled lobes.  In "all components" mode the old code emitted every lobe,
    which looked like four rectangular image-frame outlines.  If a low-density
    loop encloses the other component boxes, it is the actual artwork boundary;
    keep that boundary only.
    """
    if len(loops) < 3:
        return loops
    bounds = [loop_bounds(loop) for loop in loops]
    for index, candidate in enumerate(loops):
        cb = bounds[index]
        box_area = max(1.0, float(cb[2] - cb[0] + 1) * float(cb[3] - cb[1] + 1))
        density = abs(polygon_area(candidate)) / box_area
        enclosed = sum(1 for j, item in enumerate(bounds)
                       if j != index and bbox_contains(cb, item, margin=2.0))
        # A sparse ring enclosing at least two other components is a strong
        # signal that those components are interior colour islands, not
        # separate contour objects.
        if enclosed >= max(2, int(math.ceil((len(loops) - 1) * 0.6))) and density < 0.22:
            return [candidate]
    return loops


def perpendicular_distance(point, start, end):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if dx == 0 and dy == 0:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    return abs(dy * point[0] - dx * point[1] + end[0] * start[1] - end[1] * start[0]) / math.hypot(dx, dy)


def rdp(points, epsilon):
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    distance, index = 0.0, 0
    for i in range(1, len(points) - 1):
        current = perpendicular_distance(points[i], start, end)
        if current > distance:
            distance, index = current, i
    if distance > epsilon:
        left = rdp(points[: index + 1], epsilon)
        right = rdp(points[index:], epsilon)
        return left[:-1] + right
    return [start, end]


def simplify_closed(points, epsilon):
    if len(points) < 6:
        return points
    anchor = min(range(len(points)), key=lambda index: (points[index][0], points[index][1]))
    rotated = points[anchor:] + points[:anchor] + [points[anchor]]

    # RDP is allowed to remove nearly-collinear raster samples, but it must
    # never remove a measured inward corner.  Otherwise a narrow concave notch
    # becomes a straight chord and the final quadratic smoothing can bridge
    # across the artwork.  Split the closed loop at concave anchors, simplify
    # each span independently, then join the spans back together.
    base = rotated[:-1]
    orientation = 1.0 if polygon_area(base) >= 0 else -1.0
    protected = []
    count = len(base)
    # A one-pixel raster tooth can have the same signed cross product as a
    # real concave corner.  Measure the notch over a wider local chord and
    # protect it only when it has meaningful geometric depth.  This mirrors
    # Image Trace path fitting: tiny stair-steps are simplified, while deep
    # inward corners remain exact.
    probe = max(3, min(24, int(round(max(1.0, epsilon) * 2.5))))
    # Require a meaningful notch depth.  A threshold close to epsilon keeps
    # one-pixel staircase teeth alive; Image Trace-style fitting should remove
    # those while retaining real inward corners.
    depth_limit = max(4.0, float(epsilon) * 3.0)
    for index in range(count):
        prev_point = base[(index - 1) % count]
        point = base[index]
        next_point = base[(index + 1) % count]
        ax = point[0] - prev_point[0]
        ay = point[1] - prev_point[1]
        bx = next_point[0] - point[0]
        by = next_point[1] - point[1]
        turn = ax * by - ay * bx
        if turn * orientation < -0.25:
            before = base[(index - probe) % count]
            after = base[(index + probe) % count]
            depth = perpendicular_distance(point, before, after)
            # Keep only a local extremum of the concavity.  Adjacent staircase
            # samples usually have nearly identical depth and are collapsed.
            prev_depth = perpendicular_distance(base[(index - 1) % count],
                                                base[(index - probe - 1) % count],
                                                base[(index + probe - 1) % count])
            next_depth = perpendicular_distance(base[(index + 1) % count],
                                                base[(index - probe + 1) % count],
                                                base[(index + probe + 1) % count])
            # Keep local depth maxima only.  A flat run of adjacent concave
            # samples is a raster stair-step, not a set of separate corners.
            if (depth >= depth_limit and
                    depth >= prev_depth + 0.25 and
                    depth >= next_depth + 0.25):
                protected.append(index)

    if not protected:
        simplified = rdp(rotated, epsilon)
    else:
        protected = sorted(set(protected))
        chunks = []
        for position, start in enumerate(protected):
            end = protected[(position + 1) % len(protected)]
            if end <= start:
                segment = base[start:] + base[:end + 1]
            else:
                segment = base[start:end + 1]
            if len(segment) >= 3:
                reduced = rdp(segment, epsilon)
            else:
                reduced = segment
            if position:
                reduced = reduced[1:]
            chunks.extend(reduced)
        # The chunk join repeats the first protected point; remove only that
        # duplicate so all concave anchors remain part of the closed loop.
        if len(chunks) > 1 and chunks[0] == chunks[-1]:
            chunks.pop()
        simplified = chunks + [chunks[0]] if chunks else rotated
    return simplified[:-1] if len(simplified) > 3 else points


def chaikin(points, passes):
    result = points
    for _ in range(passes):
        refined = []
        for index, point in enumerate(result):
            next_point = result[(index + 1) % len(result)]
            refined.append((point[0] * 0.75 + next_point[0] * 0.25, point[1] * 0.75 + next_point[1] * 0.25))
            refined.append((point[0] * 0.25 + next_point[0] * 0.75, point[1] * 0.25 + next_point[1] * 0.75))
        result = refined
    return result


def write_svg(path, width, height, loops, args):
    detail = max(0, min(10, int(args.detail)))
    smooth = max(0, min(10, int(args.smooth)))
    # The trace is intentionally simplified before curve fitting.  A
    # pixel-by-pixel boundary makes Illustrator paths jagged and needlessly
    # heavy.  Detail retains more local shape; smoothing raises the tolerance
    # slightly so its higher settings also reduce the number of anchor points.
    # The old 100% detail result is now reached at 20%; above 20% the extra
    # range performs progressively stronger node cleanup.  Likewise, the old
    # 100% smoothing result is reached at 40%, with later values tightening
    # the path a little further.
    effective_detail = remap_detail_control(detail)
    effective_smooth = remap_smooth_control(smooth)
    smooth_for_epsilon = effective_smooth * (1.0 - 0.65 * (effective_detail / 10.0))
    late_detail_cleanup = max(0.0, float(detail - 2) / 8.0)
    late_smooth_cleanup = max(0.0, float(smooth - 4) / 6.0)
    epsilon = (0.90 + (10.0 - effective_detail) * 0.38 +
               smooth_for_epsilon * 0.12 +
               late_detail_cleanup * 0.70 +
               late_smooth_cleanup * 0.45)
    paths = []
    emitted_bounds = [float(width), float(height), 0.0, 0.0]
    for points in loops:
        points = simplify_closed(points, epsilon)
        if len(points) < 3:
            continue
        for x, y in points:
            emitted_bounds[0] = min(emitted_bounds[0], x)
            emitted_bounds[1] = min(emitted_bounds[1], y)
            emitted_bounds[2] = max(emitted_bounds[2], x)
            emitted_bounds[3] = max(emitted_bounds[3], y)
        # Use a corner-safe quadratic B-spline for rounded mode.  Unlike a
        # Catmull-Rom spline it does not overshoot concave corners, which is
        # what made the old outline leave the coloured artwork.  Sharp mode
        # remains a true polygon.
        if args.corner == "round" and effective_smooth > 0:
            paths.append(closed_curve_path(points, effective_smooth))
        else:
            commands = ["M %.2f %.2f" % points[0]]
            commands.extend("L %.2f %.2f" % point for point in points[1:])
            commands.append("Z")
            paths.append(" ".join(commands))
    stroke_width = max(0.4, float(args.dpi) * 0.2 / 25.4)
    svg = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" data-songuo-contour-bounds="%.4f,%.4f,%.4f,%.4f">' % (
            width, height, width, height,
            emitted_bounds[0], emitted_bounds[1], emitted_bounds[2], emitted_bounds[3]),
        '<g fill="none" stroke="%s" stroke-width="%.3f" stroke-linejoin="%s" stroke-linecap="round">' % (args.color, stroke_width, "round" if args.corner == "round" else "miter"),
    ]
    svg.extend('<path d="%s"/>' % value for value in paths)
    svg.extend(("</g>", "</svg>"))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(svg))


def write_pbm(path, mask):
    """Write a binary PBM where foreground pixels are black (bit value 1)."""
    binary = np.asarray(mask, dtype=np.bool_)
    height, width = binary.shape
    packed = np.packbits(binary.astype(np.uint8), axis=1)
    with open(path, "wb") as handle:
        handle.write(("P4\n%d %d\n" % (width, height)).encode("ascii"))
        handle.write(packed.tobytes())


def loops_to_silhouette_mask(width, height, loops):
    """Rasterize only the accepted outer loops for Potrace.

    The colour mask can contain internal colour islands, holes and tiny UI
    remnants. Passing that full mask to Potrace creates many unrelated paths.
    The component tracer has already decided which boundaries are real; fill
    those outer polygons and give Potrace one clean silhouette per accepted
    component. This is the missing separation between pixel recognition and
    curve fitting.
    """
    canvas = Image.new("1", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(canvas)
    for loop in loops:
        if len(loop) < 3:
            continue
        polygon = [(float(x), float(y)) for x, y in loop]
        draw.polygon(polygon, fill=1)
    return np.asarray(canvas, dtype=np.uint8) > 0


def potrace_executable():
    candidate = os.path.join(ROOT, "potrace.exe")
    if os.path.isfile(candidate):
        return candidate
    # Also allow a system Potrace installation when the bundled binary is
    # unavailable during development. The CEP package ships the binary above.
    return "potrace"


def potrace_svg(path, width, height, mask, args):
    """Trace the binary artwork mask with the reference plugin's Potrace.

    Potrace performs the curve optimization that the old Python quadratic
    writer could not reproduce. The PBM is generated from the selected
    artwork mask, so the engine never sees the screenshot rectangle or UI
    overlays.
    """
    detail = max(0, min(10, int(args.detail)))
    smooth = max(0, min(10, int(args.smooth)))
    # Higher detail keeps smaller components and tighter corners. Higher
    # smoothing raises Potrace's curve tolerance and removes pixel teeth.
    # Potrace's defaults are tuned for raw bitmap tracing. SmartContour
    # already performs content segmentation before this step, so use a
    # slightly stronger speckle filter and curve optimisation to remove
    # one-pixel staircase teeth without flattening real concave corners.
    turdsize = max(1, min(20, int(round(2 + smooth * 1.15))))
    alphamax = max(0.45, min(1.8, 0.85 + (10.0 - detail) * 0.055))
    opttolerance = max(0.08, min(1.0, 0.16 + smooth * 0.07))
    pbm_path = None
    generated_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="songuo_contour_", suffix=".pbm", delete=False) as handle:
            pbm_path = handle.name
        generated_path = path + ".potrace.svg"
        write_pbm(pbm_path, mask)
        command = [potrace_executable(), "--svg", "--cleartext",
                   "--tight", "--turdsize", str(turdsize),
                   "--alphamax", "%.3f" % alphamax,
                   "--opttolerance", "%.3f" % opttolerance,
                   "--unit", "1", "--color", args.color,
                   "--group",
                   "--output", generated_path, pbm_path]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                check=False, text=True, timeout=120)
        if result.returncode != 0 or not os.path.isfile(generated_path):
            detail_text = (result.stderr or result.stdout or "Potrace returned no output").strip()
            raise RuntimeError(detail_text)
        with open(generated_path, "r", encoding="utf-8", errors="replace") as handle:
            source = handle.read()
        # Potrace emits a tight viewBox. Keep the traced artwork's actual
        # bounds in metadata; placement code uses this to restore the source
        # selection position without stretching to the screenshot frame.
        view_match = re.search(r"viewBox=\"\s*([-0-9.]+)\s+([-0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*\"", source, re.I)
        path_body = re.search(r"(<path\b[^>]*>)", source, re.I)
        if not view_match or not path_body:
            raise RuntimeError("Potrace SVG 格式无效")
        vx = float(view_match.group(1)); vy = float(view_match.group(2))
        vw = max(1.0, float(view_match.group(3))); vh = max(1.0, float(view_match.group(4)))
        # Potrace coordinates are in its local tight viewport. The PBM mask
        # was cropped by --tight, so infer the crop offset from the foreground
        # pixel bounds and map it back to the original image pixel space.
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise RuntimeError("Potrace 输入掩膜为空")
        min_x = float(xs.min()); min_y = float(ys.min())
        max_x = float(xs.max() + 1); max_y = float(ys.max() + 1)
        tight_w = max(1.0, max_x - min_x); tight_h = max(1.0, max_y - min_y)
        scale_x = tight_w / vw; scale_y = tight_h / vh
        # Preserve Potrace's path commands but normalize the root viewport to
        # the original capture. This keeps transparent margins and placement
        # metadata consistent with the existing host.jsx mapper.
        root_match = re.search(r"<svg\b[^>]*>", source, re.I)
        close_match = re.search(r"</svg>", source, re.I)
        if not root_match or not close_match:
            raise RuntimeError("Potrace SVG 根节点无效")
        # Potrace emits nested groups and a y-axis transform. Do not replace
        # the first group with a regex back-reference (that used to insert a
        # control character into the SVG). Wrap the complete original body in
        # a new transform group so all original Potrace transforms are kept.
        transform = 'translate(%.4f %.4f) scale(%.8f %.8f)' % (min_x - vx * scale_x, min_y - vy * scale_y, scale_x, scale_y)
        root = '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" data-songuo-contour-bounds="%.4f,%.4f,%.4f,%.4f">' % (
            width, height, width, height, min_x, min_y, max_x, max_y)
        body = source[root_match.end():close_match.start()]
        stroke_width = max(0.4, float(args.dpi) * 0.2 / 25.4)
        # Potrace writes a filled path group (fill=<colour>, stroke=none).
        # SmartContour is an outline tool, so override those presentation
        # attributes before importing into Illustrator. Without this,
        # Illustrator can display a filled silhouette instead of the requested
        # editable contour line, and the wrapper group's fill="none" is
        # ignored because child attributes have higher precedence.
        body = re.sub(r'fill="#[0-9A-Fa-f]{3,8}"\s+stroke="none"',
                      'fill="none" stroke="%s" stroke-width="%.3f" stroke-linejoin="round" stroke-linecap="round"' % (args.color, stroke_width),
                      body, flags=re.I)
        normalized = root + '<g transform="%s" fill="none" stroke="%s" stroke-width="%.3f" stroke-linejoin="round" stroke-linecap="round">' % (transform, args.color, stroke_width) + body + '</g></svg>'
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(normalized)
        return True
    finally:
        for candidate in (pbm_path, generated_path):
            if candidate:
                try:
                    os.remove(candidate)
                except OSError:
                    pass


def remap_detail_control(value):
    """Map UI detail: 20% equals the previous 100% detail strength."""
    return min(10.0, max(0.0, float(value)) * 5.0)


def remap_smooth_control(value):
    """Map UI smoothing: 40% equals the previous 100% strength."""
    return min(10.0, max(0.0, float(value)) * 2.5)


def closed_curve_path(points, smoothing=5):
    """Return a closed, corner-safe quadratic path around contour points.

    The midpoint endpoints keep the curve inside the polygon's local hull;
    this avoids Catmull-Rom overshoot on sharp/concave artwork corners while
    still removing raster stair-steps.  Smoothing 1–10 controls how far each
    endpoint moves toward the midpoint (0 is handled as a polygon by caller).
    """
    count = len(points)
    if count < 4:
        commands = ["M %.2f %.2f" % points[0]]
        commands.extend("L %.2f %.2f" % point for point in points[1:])
        commands.append("Z")
        return " ".join(commands)
    amount = max(0.08, min(0.68, float(smoothing) * 0.068))
    # A single smoothing amount for the whole loop destroys inward notches.
    # Classify turns first: concave vertices get almost no midpoint pull,
    # while convex runs can still be rounded to remove raster stair-steps.
    orientation = 1.0 if polygon_area(points) >= 0 else -1.0
    corner_factors = []
    for index in range(count):
        prev_point = points[(index - 1) % count]
        point = points[index]
        next_point = points[(index + 1) % count]
        ax = point[0] - prev_point[0]
        ay = point[1] - prev_point[1]
        bx = next_point[0] - point[0]
        by = next_point[1] - point[1]
        turn = (ax * by) - (ay * bx)
        # Keep the measured position at concave notches.  A small tolerance
        # avoids treating nearly-collinear anti-aliased samples as corners.
        if turn * orientation < -0.25:
            # Concave vertices are measured notches, not raster noise.  Do
            # not pull them toward a midpoint: that would fill the notch and
            # make the generated path larger than the coloured pixels.
            corner_factors.append(0.0)
        elif abs(turn) < 0.75:
            corner_factors.append(0.55)
        else:
            corner_factors.append(1.0)
    def midpoint(a, b):
        return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
    def blend(a, b, t):
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    first_mid = midpoint(points[-1], points[0])
    commands = ["M %.2f %.2f" % first_mid]
    for index in range(count):
        control = points[index]
        target = midpoint(points[index], points[(index + 1) % count])
        # At low smoothing retain more of the measured boundary point; at
        # high smoothing move toward the stable midpoint to round teeth.
        # For a segment touching a concave vertex, use the smaller factor on
        # either end so the notch remains visibly attached to the artwork.
        segment_amount = amount * min(corner_factors[index],
                                      corner_factors[(index + 1) % count])
        endpoint = blend(points[(index + 1) % count], target, segment_amount)
        commands.append("Q %.2f %.2f %.2f %.2f" % (
            control[0], control[1], endpoint[0], endpoint[1]))
    commands.append("Z")
    return " ".join(commands)


def main():
    args = parse_args()
    image = ImageOps.exif_transpose(Image.open(args.input)).convert("RGBA")
    args.image_width_px = image.width
    args.image_height_px = image.height
    mask = build_foreground(image, args)
    # Trace components independently.  A global edge graph can incorrectly
    # bridge diagonal/touching regions and produce an oversized octagon that
    # does not exist in the source artwork.
    loops = component_outer_loops(mask)
    minimum_area = max(16.0, image.width * image.height * 0.00002)
    loops = [loop for loop in loops if abs(polygon_area(loop)) > minimum_area]
    loops.sort(key=lambda loop: abs(polygon_area(loop)), reverse=True)
    # SmartContour is an artwork-outline tool: even when the legacy UI passes
    # ``--all-components=1``, prefer one silhouette when the coloured pixels
    # clearly belong to a single enclosing mark.  This prevents inner colour
    # islands (for example the four red blocks in a logo) from becoming four
    # rectangular contour objects.
    loops = collapse_enclosed_component_loops(loops)
    if not args.all_components and loops:
        # Keep every meaningful colour component for the normal “外轮廓”
        # mode. A logo can legitimately contain disconnected colour lobes;
        # reducing it to the single largest component loses most of the
        # artwork. Potrace groups these paths into one placed result, while
        # tiny remnants have already been removed by the adaptive threshold.
        loops = loops[:24]
    # Apply offset only after the colour-content loops have been selected.
    # This is the key distinction from the previous implementation: the
    # source mask remains untouched, and the requested millimetres are mapped
    # onto the closed vector boundary itself.
    loops = apply_path_offset(loops, args)
    if not loops:
        raise RuntimeError("No visible outer contour was detected.")
    # Potrace is the primary contour engine copied from the reference plugin.
    # Fall back to the dependency-free writer if the binary is unavailable or
    # rejects an unusual image; the fallback still uses the same foreground
    # mask and never traces the screenshot frame.
    if args.engine == "potrace":
        try:
            trace_mask = loops_to_silhouette_mask(image.width, image.height, loops)
            if potrace_svg(args.output, image.width, image.height, trace_mask, args):
                return
        except Exception as potrace_error:
            print("Potrace fallback: %s" % potrace_error, file=sys.stderr)
    write_svg(args.output, image.width, image.height, loops, args)


if __name__ == "__main__":
    main()
