from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size, *, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / name
    if path.is_file():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def save_chart(rows, output):
    """Render a labeled preview on machines without the supplied scorer dependencies."""
    rows = sorted(rows, key=lambda row: date.fromisoformat(row["date"]))
    rates = [float(row["predicted_rate"]) for row in rows]
    low, high = min(rates), max(rates)
    padding = max(5, (high - low) * 0.2)
    low, high = max(0, low - padding), high + padding
    image = Image.new("RGB", (1500, 680), "white")
    draw = ImageDraw.Draw(image)
    teal, ink, muted, grid = "#064A56", "#192E34", "#455A60", "#D9E2E4"

    draw.text((80, 42), "December 2025 predicted load rate", font=font(46, bold=True), fill=ink)
    draw.text((82, 108), "Predicted rate ($)", font=font(25), fill=muted)
    left, right, top, bottom = 186, 1405, 178, 520
    for index in range(5):
        fraction = index / 4
        ordinate = bottom - fraction * (bottom - top)
        draw.line((left, ordinate, right, ordinate), grid, width=2)
        draw.text((left - 16, ordinate), f"${low + fraction * (high - low):,.0f}",
                  font=font(24), fill=muted, anchor="rm")

    points = [(left + i * (right - left) / 30, bottom - (rate - low) / (high - low) * (bottom - top))
              for i, rate in enumerate(rates)]
    draw.line(points, teal, width=5)
    for abscissa, ordinate in points:
        draw.ellipse((abscissa - 4, ordinate - 4, abscissa + 4, ordinate + 4), fill=teal)
    for index in (0, 5, 10, 15, 20, 25, 30):
        draw.text((points[index][0], bottom + 16), f"Dec {index + 1}", font=font(22), fill=muted, anchor="mt")

    draw.text((82, 600), "Lexington to Fort Wayne  |  360 miles  |  Dry Van  |  32,000 lb",
              font=font(24), fill=ink)
    draw.text((82, 636), "Local preview generated from the 31 submitted inputs", font=font(21), fill=muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
