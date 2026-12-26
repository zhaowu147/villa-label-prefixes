"""Render measured counts only. Requires Pillow, independently of reproduction."""
from functools import lru_cache
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "evidence/results.json").read_text())["patched"]
cases = [(path, item) for path, item in sorted(data.items(), reverse=False) if "level5" in item]
cases.sort(key=lambda pair: ("0009b" in pair[0], pair[0]))
paper = "#FAF9F5"
navy = "#172B37"
muted = "#49616C"
teal = "#006F65"
orange = "#AC4D19"
gray = "#8997A1"
line = "#D8E0DE"
im = Image.new("RGB", (1640, 1160), paper)
g = ImageDraw.Draw(im)


@lru_cache(maxsize=None)
def font(size, weight):
    family = Path("/System/Library/Fonts/Avenir Next.ttc")
    if family.exists():
        return ImageFont.truetype(str(family), size, index=weight)
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if weight in (0, 2)
                              else "DejaVuSans.ttf", size)


def label(x, y, text, size=26, ink=navy, weight=5, anchor="lm"):
    g.text((x, y), text, font=font(size, weight), anchor=anchor, fill=ink)


def divider(y):
    g.line((66, y, 1574, y), fill=line, width=2)


def bar(x, y, number, color):
    width = round(610 * number / 6000)
    g.rectangle((x, y, x + width, y + 10), fill=color)


def columns(y, vals, bold=False):
    for x, n, shade in zip((1110, 1330, 1545), vals, (muted, teal, orange)):
        label(x, y, f"{n:,}", 32 if bold else 28, shade, 0 if bold else 2, "rm")


label(66, 56, "VESUVIUS CHALLENGE     /     INK DETECTION                                        VILLA   c8f4980973", 22, teal, 2)
label(64, 130, "Six v2 label sets become selectable", 65, navy, 0)
label(67, 202, "An explicit label prefix resolves the ink, supervision and validation files together.", 32, muted)
divider(250)
label(68, 295, "Explicit v2 request", 29, navy, 2)
label(420, 295, "Original     0 of 6", 30, muted, 2)
label(890, 295, "Patched     6 of 6", 30, teal, 2)
label(1570, 295, "w013 stays excluded", 23, muted, 5, "rm")
divider(340)
label(67, 390, "Candidate patches", 32, navy, 0)
label(400, 390, "Training count", 24, muted, 2)
for x, txt, color in zip((1110, 1330, 1545),
                         ("v1 train", "v2 train", "v2 validation"), (muted, teal, orange)):
    label(x, 390, txt, 25, color, 2, "rm")
totals = [0, 0, 0]
for i, (path, run) in enumerate(cases):
    y = 454 + i * 64
    code = path.split("/")[-1].split("_")[0]
    title = f"PHerc1667   {code}" if code != "auto" else "PHerc0009B *"
    label(67, y, title, 26, navy, 2)
    vals = [run["default"]["train_candidates"], run["requested_v2"]["train_candidates"],
            run["requested_v2"]["validation_candidates"]]
    bar(400, y - 14, vals[0], gray)
    bar(400, y + 3, vals[1], teal)
    columns(y, vals)
    totals = [total + n for total, n in zip(totals, vals)]
divider(818)
label(67, 862, "All six cases", 30, navy, 0)
label(400, 862, "v1 validation count was zero in every case.", 23, muted)
columns(862, totals, True)
g.rectangle((0, 921, 1640, 1160), fill=navy)
label(67, 964, "w029", 27, "#8FDDCC", 0)
label(197, 964, "All 1,446 v1 supervision pixels fall inside the v2 validation mask at level 5.", 28, "#FFFFFF", 2)
label(67, 1015, "The original default and the patched default produce identical candidates. The v2 split is opt-in.", 24, "#E2EAE9")
label(67, 1060, "* PHerc0009B yields fewer training candidates. Its reported image alignment issue remains unresolved.", 23, "#E2EAE9")
label(67, 1106, "Flat discovery at level 5   /   17 × 256 × 256 patches   /   No model training or accuracy measurement", 22, "#AFBEC0")
im.save(HERE / "evidence/comparison.png")
