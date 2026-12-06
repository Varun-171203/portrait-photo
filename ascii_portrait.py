#!/usr/bin/env python3
"""
Living ASCII Portrait — photo to ASCII art (Python version)

Recreates the effect from the @just.tanya23 reel "Living ASCII Portrait":
a normal selfie converted into thousands of crisp characters on black.

How it works:
  1. Load photo (respecting EXIF rotation) -> optional black-border trim
  2. Measure monospace font metrics so the portrait keeps exact 1:1 proportions
  3. High-quality Lanczos resize + local sharpness & contrast enhancement
  4. Map brightness to density-balanced characters (and color in --color mode)
  5. Save crisp high-res .png + .txt

Usage:
  python ascii_portrait.py photo.jpg --color
  python ascii_portrait.py photo.jpg --cols 320 --color --out my-portrait.png
  python ascii_portrait.py photo.jpg --invert
    (use --invert when your photo has a LIGHT background, e.g. a wall.)

Needs: Pillow  (pip install Pillow)
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

# Density-calibrated character ramps (ordered from lightest to heaviest ink,
# avoiding horizontal '-'/'=' scanline striping across skin tones).
RAMPS = {
    "detailed": " .:,;*r+cxsitoaeomOM8#B&Q@",
    "classic": " .:-=+*#%@",
    "blocks": " ░▒▓█",
}

# Approximate relative ink weight (0..1) per ramp character for color compensation
_BASE_WEIGHTS = {
    " ": 0.0, ".": 0.12, ",": 0.20, ":": 0.20, ";": 0.28, "-": 0.18,
    "=": 0.42, "+": 0.42, "*": 0.36, "r": 0.40, "c": 0.46, "x": 0.48,
    "s": 0.51, "i": 0.52, "t": 0.55, "o": 0.59, "a": 0.65, "e": 0.66,
    "m": 0.69, "O": 0.74, "M": 0.76, "8": 0.80, "#": 0.82, "%": 0.82,
    "B": 0.86, "&": 0.88, "Q": 0.91, "@": 1.00,
    "░": 0.30, "▒": 0.55, "▓": 0.80, "█": 1.00,
}

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/Library/Fonts/Courier New.ttf",
]


def load_mono_font(font_size: int = 12, font_path: str | None = None) -> ImageFont.ImageFont:
    """Load a crisp TrueType monospace font across Windows/Linux/macOS."""
    candidates = ([font_path] if font_path else []) + FONT_CANDIDATES
    for path in candidates:
        if path and Path(path).is_file():
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def measure_cell(font: ImageFont.ImageFont, font_size: int) -> tuple[float, int]:
    """Measure exact character advance width and balanced cell height."""
    try:
        char_w = float(font.getlength("M"))
    except AttributeError:
        probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        box = probe.textbbox((0, 0), "M", font=font)
        char_w = float(box[2] - box[0] or font_size * 0.6)

    try:
        ascent, descent = font.getmetrics()
        char_h = max(1, round((ascent + descent) * 0.92))
    except AttributeError:
        probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        box = probe.textbbox((0, 0), "Mg", font=font)
        char_h = max(1, (box[3] - box[1]) + 2)

    return max(1.0, char_w), char_h


def _get_pixels(img: Image.Image) -> list:
    if hasattr(img, "get_flattened_data"):
        return list(img.get_flattened_data())
    return list(img.getdata())


def _prepare_image(image_path: str, trim: bool = False) -> Image.Image:
    """Open image, honor EXIF orientation, composite alpha on black, optionally trim."""
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, "black")
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")

    if trim:
        bbox = img.convert("L").point(lambda p: 255 if p > 12 else 0).getbbox()
        if bbox:
            mx = max(4, int(img.width * 0.02))
            my = max(4, int(img.height * 0.02))
            img = img.crop((
                max(0, bbox[0] - mx),
                max(0, bbox[1] - my),
                min(img.width, bbox[2] + mx),
                min(img.height, bbox[3] + my),
            ))
    return img


def _resize_and_enhance(img: Image.Image, cols: int, rows: int,
                        gamma: float = 1.0, contrast: float = 1.2,
                        sharpness: float = 1.35) -> Image.Image:
    """High-quality Lanczos resize plus balanced local sharpness and contrast."""
    small = img.resize((cols, rows), Image.Resampling.LANCZOS)
    if contrast != 1.0:
        small = ImageEnhance.Contrast(small).enhance(contrast)
    if sharpness > 1.0:
        small = small.filter(ImageFilter.UnsharpMask(
            radius=1.0, percent=int((sharpness - 1.0) * 95), threshold=3
        ))
    if gamma != 1.0:
        small = small.point(lambda p: int(255 * ((p / 255.0) ** gamma)))
    return small


def _vivid_color(red: int, green: int, blue: int, ink_weight: float) -> tuple[int, int, int]:
    """Boost saturation and compensate for character ink coverage without hue clipping."""
    avg = (red + green + blue) / 3.0
    sat_r = avg + (red - avg) * 1.28
    sat_g = avg + (green - avg) * 1.28
    sat_b = avg + (blue - avg) * 1.28

    # Compensate darkening caused by sparse character strokes on black background
    gain = 1.0 / (0.55 + 0.45 * max(0.15, ink_weight))
    r, g, b = sat_r * gain, sat_g * gain, sat_b * gain
    peak = max(r, g, b)
    if peak > 255.0:
        scale = 255.0 / peak
        r, g, b = r * scale, g * scale, b * scale
    return (
        max(0, min(255, round(r))),
        max(0, min(255, round(g))),
        max(0, min(255, round(b))),
    )


def photo_to_ascii(image_path: str, cols: int = 260, invert: bool = False,
                   gamma: float = 0.9, trim: bool = False,
                   ramp_name: str = "detailed", contrast: float = 1.25,
                   sharpness: float = 1.35, char_aspect: float = 0.55) -> list[str]:
    """Convert a photo file into rows of ASCII characters."""
    ramp = RAMPS.get(ramp_name, RAMPS["detailed"])
    if invert:
        ramp = ramp[::-1]

    img = _prepare_image(image_path, trim=trim).convert("L")
    w, h = img.size
    rows = max(1, round(cols * (h / w) * char_aspect))
    small = _resize_and_enhance(img, cols, rows, gamma=gamma, contrast=contrast, sharpness=sharpness)

    pixels = _get_pixels(small)
    lines = []
    n = len(ramp)
    for r in range(rows):
        row = pixels[r * cols:(r + 1) * cols]
        lines.append("".join(ramp[min(n - 1, p * n // 256)] for p in row))
    return lines


def render_color_png(image_path: str, out_path: str, cols: int = 280,
                     gamma: float = 0.88, trim: bool = False,
                     font_size: int = 12, ramp_name: str = "detailed",
                     contrast: float = 1.18, sharpness: float = 1.35,
                     invert: bool = False, font_path: str | None = None) -> list[str]:
    """Color version: crisp character grid drawn in boosted original pixel colors."""
    font = load_mono_font(font_size, font_path=font_path)
    char_w, char_h = measure_cell(font, font_size)
    char_aspect = char_w / char_h

    ramp = RAMPS.get(ramp_name, RAMPS["detailed"])
    if invert:
        ramp = ramp[::-1]

    img = _prepare_image(image_path, trim=trim)
    w, h = img.size
    rows = max(1, round(cols * (h / w) * char_aspect))
    small = _resize_and_enhance(img, cols, rows, gamma=gamma, contrast=contrast, sharpness=sharpness)
    pixels = _get_pixels(small)

    pad = 16
    canvas_w = round(cols * char_w) + pad * 2
    canvas_h = rows * char_h + pad * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), "black")
    draw = ImageDraw.Draw(canvas)

    lines = []
    n = len(ramp)
    for r in range(rows):
        line_chars = []
        y = pad + r * char_h
        for c in range(cols):
            red, green, blue = pixels[r * cols + c]
            lum = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            if not invert and lum < 12:
                line_chars.append(" ")
                continue
            # Soft shadow lift for glyph selection so dark hair/clothes keep shape
            lifted = ((lum / 255.0) ** 0.84) * 255.0
            if invert:
                idx = min(n - 1, int(lifted * n // 256))
            else:
                # Avoid near-empty '.' on dark colored features (start from denser glyphs)
                norm = max(0.0, (lifted - 12.0) / 243.0)
                idx = max(1, min(n - 1, 1 + int(norm * (n - 1.001))))
            ch = ramp[idx]
            line_chars.append(ch)
            if ch == " ":
                continue
            weight = _BASE_WEIGHTS.get(ch, idx / max(1, n - 1))
            color = _vivid_color(red, green, blue, weight)
            draw.text((round(pad + c * char_w), y), ch, fill=color, font=font)
        lines.append("".join(line_chars))
    canvas.save(out_path)
    return lines


def render_png(lines: list[str], out_path: str, font_size: int = 12,
               font_path: str | None = None) -> None:
    """Render ASCII rows as a crisp white-on-black PNG."""
    font = load_mono_font(font_size, font_path=font_path)
    char_w, char_h = measure_cell(font, font_size)

    cols = max((len(line) for line in lines), default=1)
    pad = 16
    img = Image.new("RGB", (round(cols * char_w) + pad * 2, len(lines) * char_h + pad * 2), "black")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((pad, pad + i * char_h), line, fill="white", font=font)
    img.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Photo -> high-clarity ASCII portrait")
    parser.add_argument("photo", help="Path to your selfie/photo (jpg/png)")
    parser.add_argument("--cols", type=int, default=260,
                        help="Width in characters (default 260; try 220-400 for ultra detail)")
    parser.add_argument("--font-size", type=int, default=12,
                        help="Font size in px for PNG output (default 12)")
    parser.add_argument("--font", default=None,
                        help="Optional path to a monospace .ttf/.ttc font")
    parser.add_argument("--out", default="ascii-portrait.png",
                        help="Output PNG path (default ascii-portrait.png)")
    parser.add_argument("--invert", action="store_true",
                        help="Invert brightness (for light-background photos)")
    parser.add_argument("--gamma", type=float, default=0.88,
                        help="Brightness gamma; <1 brightens shadows (default 0.88)")
    parser.add_argument("--contrast", type=float, default=1.2,
                        help="Contrast factor (default 1.2)")
    parser.add_argument("--sharpness", type=float, default=1.35,
                        help="Sharpness factor (default 1.35)")
    parser.add_argument("--ramp", choices=list(RAMPS.keys()), default="detailed",
                        help="Character ramp style: detailed (default), classic, blocks")
    parser.add_argument("--trim", action="store_true",
                        help="Crop empty black borders so subject fills frame")
    parser.add_argument("--color", action="store_true",
                        help="Color ASCII: characters in original photo colors")
    args = parser.parse_args()

    txt_path = str(Path(args.out).with_suffix(".txt"))
    if args.color:
        lines = render_color_png(
            args.photo, args.out, cols=args.cols, gamma=args.gamma,
            trim=args.trim, font_size=args.font_size, ramp_name=args.ramp,
            contrast=args.contrast, sharpness=args.sharpness,
            invert=args.invert, font_path=args.font,
        )
    else:
        font = load_mono_font(args.font_size, font_path=args.font)
        cw, ch = measure_cell(font, args.font_size)
        lines = photo_to_ascii(
            args.photo, cols=args.cols, invert=args.invert, gamma=args.gamma,
            trim=args.trim, ramp_name=args.ramp, contrast=args.contrast,
            sharpness=args.sharpness, char_aspect=cw / ch,
        )
        render_png(lines, args.out, font_size=args.font_size, font_path=args.font)
    Path(txt_path).write_text("\n".join(lines), encoding="utf-8")

    print(f"Done: {args.out} + {txt_path}  ({args.cols} x {len(lines)} characters)")


if __name__ == "__main__":
    main()
