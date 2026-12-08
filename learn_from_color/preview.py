import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import nearest_returns


def save_preview(path, scan, masks, prompts, fov):
    height, width = masks.shape[1:]
    ranges, reflectivity, valid = scan["measurements"].transpose(2, 0, 1)
    angles = scan["elevations"]
    lo, hi = np.deg2rad(fov)
    rows = np.clip(np.floor((hi - angles) * height / (hi - lo)), 0, height - 1).astype(int)
    ids = np.flatnonzero((valid > 0) & ((angles >= lo) & (angles <= hi))[:, None])
    cells = rows[:, None] * width + np.arange(width)
    winners = nearest_returns(cells.ravel()[ids], ranges.ravel()[ids], ids, height * width)
    observed = winners >= 0
    gray = np.full(height * width, 22, dtype=np.uint8)
    if observed.any():
        values = reflectivity.ravel()[winners[observed]]
        scale = max(float(np.percentile(values, 98)), 1.0)
        gray[observed] = 50 + 175 * np.sqrt(np.clip(values / scale, 0, 1))
    background = np.repeat(gray.reshape(height, width, 1), 3, axis=2)
    image = Image.new("RGB", (width, len(prompts) * (height + 36)), "#18212a")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    for index, (prompt, mask) in enumerate(zip(prompts, masks)):
        top = index * (height + 36)
        rgb = background.copy()
        rgb[mask] = 0.32 * rgb[mask] + 0.68 * np.array([60, 220, 161])
        image.paste(Image.fromarray(rgb), (0, top + 36))
        draw.text((12, top + 6), prompt, font=font, fill="white")
        if not mask.any():
            draw.text((width - 12, top + 6), "No matches", font=font, fill="#bdc7ce", anchor="ra")
    image.save(path)
