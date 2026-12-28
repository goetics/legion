#!/usr/bin/env bash
# Reproducible asset build for goetics/legion (The Pigeonhole Boar-Omnibus v2).
# Run from any directory; writes only derived bundle files under assets/ and temp work under artifacts/.
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C

work=../artifacts/production
mkdir -p "$work"
work=$(realpath "$work")
export XDG_CACHE_HOME="$work/cache" INKSCAPE_PROFILE_DIR="$work/inkscape"

source_file=source/pigeonhole-boar-omnibus.png
echo "119b2d2dff400be62e910f277d8bc77c980c3e8630ce6ac7aee2cdae9f0ad061  $source_file" | sha256sum -c -

bone='#E8E4DA'
black='#1A1918'
light_bg='#FFFFFF'
dark_bg='#0D1117'

# 1. Produce clean 1024x1024 binary masks:
#    - light_mask.png: white=ink (#1A1918), black=transparent
#    - dark_mask.png:  white=carved bone ink (#E8E4DA), black=transparent (all dark strokes punched through)
python3 - "$source_file" "$work/light_mask.png" "$work/dark_mask.png" <<'PY'
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

src, out_light, out_dark = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
size = 1024
threshold = 175

img = Image.open(src).convert("L")
arr = np.array(img)
ys, xs = np.where(arr < threshold)
crop = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

inner = int(size * 0.88)
w, h = crop.size
scale = min(inner / w, inner / h)
nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

canvas = Image.new("L", (size, size), 255)
canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))

mask = np.array(canvas) < threshold
m = mask.astype(np.uint8)
padded = np.pad(m, 1, mode="constant", constant_values=0)
nbrs = (
    padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
    + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
    + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
)
ink = mask & (nbrs >= 3)

with tempfile.TemporaryDirectory() as td:
    inp = Path(td) / "in.png"
    out_flood = Path(td) / "flood.png"
    out_dil = Path(td) / "dil.png"

    Image.fromarray(np.where(ink, 0, 255).astype(np.uint8)).save(inp)
    # Corner floodfill + 4 open-air interior loops (gallows brace, rope loop, key bow, curled tail)
    seeds = [(0, 0), (size - 1, 0), (0, size - 1), (size - 1, size - 1)]
    # First find exterior hull to locate enclosed open-air seeds deterministically
    base_cmd = " ".join(f"color {sx},{sy} floodfill" for sx, sy in seeds)
    subprocess.run(
        ["magick", str(inp), "-colorspace", "Gray", "-fill", "gray(50%)", "-draw", base_cmd, str(out_flood)],
        check=True,
    )
    filled0 = np.array(Image.open(out_flood).convert("L"))
    hull0 = np.abs(filled0.astype(np.int16) - 128) > 10

    for x0, y0, x1, y1 in (
        (545, 210, 610, 260),  # gallows brace
        (630, 170, 655, 220),  # rope loop
        (628, 250, 662, 285),  # key bow
        (885, 390, 920, 425),  # curled tail loop
    ):
        sub = (~ink[y0:y1, x0:x1]) & hull0[y0:y1, x0:x1]
        sy_arr, sx_arr = np.where(sub)
        if len(sy_arr) > 0:
            seeds.append((x0 + int(sx_arr[len(sx_arr) // 2]), y0 + int(sy_arr[len(sy_arr) // 2])))

    full_cmd = " ".join(f"color {sx},{sy} floodfill" for sx, sy in seeds)
    subprocess.run(
        ["magick", str(inp), "-colorspace", "Gray", "-fill", "gray(50%)", "-draw", full_cmd, str(out_flood)],
        check=True,
    )
    filled = np.array(Image.open(out_flood).convert("L"))
    hull = np.abs(filled.astype(np.int16) - 128) > 10

    Image.fromarray(np.where(hull, 255, 0).astype(np.uint8)).save(inp)
    subprocess.run(
        ["magick", str(inp), "-morphology", "Dilate", "Disk:3.5", str(out_dil)],
        check=True,
    )
    dilated = np.array(Image.open(out_dil).convert("L")) > 127
    dark_carved = dilated & (~ink)

Image.fromarray(np.where(ink, 255, 0).astype(np.uint8)).save(out_light)
Image.fromarray(np.where(dark_carved, 255, 0).astype(np.uint8)).save(out_dark)
PY

# 2. Vector-trace 512x512 master SVGs via potrace (2x supersampled)
trace() {
    local mask_png=$1 color=$2 dest=$3
    local side=2048
    local scale
    scale=$(awk -v n="$side" 'BEGIN {printf "%.15f",512/(10*n)}')
    magick "$mask_png" -filter Catrom -resize "${side}x${side}" -threshold 50% \
        -negate pbm:- | potrace -s -t 2 -a 0.8 -O 0.15 \
        --turnpolicy minority -o "$work/trace.svg"
    {
        echo '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512" role="img" aria-label="legion">'
        echo "<g fill=\"$color\" fill-rule=\"evenodd\" transform=\"translate(0 512) scale($scale -$scale)\">"
        sed -n '/^<path /,/^<\/g>/p' "$work/trace.svg"
        echo '</svg>'
    } > "$dest"
    xmllint --noout "$dest"
}

render_svg() {
    inkscape "$1" --export-width="$2" --export-height="$3" --export-filename="$4" 2>"$work/inkscape.log" || {
        cat "$work/inkscape.log" >&2
        exit 1
    }
}

trace "$work/light_mask.png" "$black" legion-mark-light.svg
trace "$work/dark_mask.png" "$bone" legion-mark-dark.svg

# 3. Export 1024x1024 mark PNGs (dark = transparent; light = opaque #FFFFFF backdrop)
render_svg legion-mark-dark.svg 1024 1024 "$work/mark-dark.png"
magick "$work/mark-dark.png" -strip PNG32:legion-mark-dark.png

render_svg legion-mark-light.svg 1024 1024 "$work/mark-light-raw.png"
magick -size 1024x1024 "xc:$light_bg" "$work/mark-light-raw.png" -composite -alpha remove -alpha off -strip legion-mark-light.png

# 4. Outline Liberation Serif typography (zero live <text> nodes) for lockups & OG card
fc-match 'Liberation Serif' | grep -q LiberationSerif

cat > "$work/lockup-text.svg" <<'SVG'
<svg xmlns="http://www.w3.org/2000/svg" width="512" height="620">
  <text x="256" y="505" text-anchor="middle" font-family="Liberation Serif" font-size="88" letter-spacing="4">legion</text>
</svg>
SVG
inkscape "$work/lockup-text.svg" --export-text-to-path --export-plain-svg -o "$work/lockup-outlined.svg" 2>"$work/inkscape.log"
lockup_word_d=$(xmllint --xpath "string((//*[local-name()='path'])[1]/@d)" "$work/lockup-outlined.svg")

build_lockup() {
    local mark_svg=$1 color=$2 dest=$3
    {
        echo '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="620" viewBox="0 0 512 620" role="img" aria-label="legion">'
        echo '<g transform="translate(16 15) scale(0.9375)">'
        sed '1d;$d' "$mark_svg"
        echo '</g>'
        echo "<path fill=\"$color\" d=\"$lockup_word_d\"/>"
        echo '</svg>'
    } > "$dest"
    xmllint --noout "$dest"
}

build_lockup legion-mark-dark.svg "$bone" legion-lockup-dark.svg
build_lockup legion-mark-light.svg "$black" legion-lockup-light.svg

render_svg legion-lockup-dark.svg 512 620 "$work/lockup-dark.png"
magick "$work/lockup-dark.png" -strip PNG32:legion-lockup-dark.png

render_svg legion-lockup-light.svg 512 620 "$work/lockup-light-raw.png"
magick -size 512x620 "xc:$light_bg" "$work/lockup-light-raw.png" -composite -alpha remove -alpha off -strip legion-lockup-light.png

# 5. Build multi-size favicon.ico (16x16 & 32x32, #E8E4DA on #0D1117) from favicon.svg
sed "s/$black/$bone/g" favicon.svg > "$work/favicon-dark.svg"
render_svg "$work/favicon-dark.svg" 128 128 "$work/fav128.png"
magick -size 128x128 "xc:$dark_bg" "$work/fav128.png" -composite -alpha off "$work/fav128-bg.png"
magick "$work/fav128-bg.png" -filter Lanczos -resize 32x32 "$work/fav32.png"
magick "$work/fav128-bg.png" -filter Lanczos -resize 16x16 "$work/fav16.png"
magick "$work/fav16.png" "$work/fav32.png" favicon.ico

# 6. Build 1200x630 OpenGraph social card (og-card.svg + og-card.png)
cat > "$work/og-labels.svg" <<'SVG'
<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630">
  <text x="515" y="298" font-family="Liberation Serif" font-size="136" letter-spacing="2">legion</text>
  <text x="515" y="396" font-family="Liberation Serif" font-size="32">Quota-aware routing for coding swarms</text>
</svg>
SVG
inkscape "$work/og-labels.svg" --export-text-to-path --export-plain-svg -o "$work/og-outlined.svg" 2>"$work/inkscape.log"
og_title_d=$(xmllint --xpath "string((//*[local-name()='path'])[1]/@d)" "$work/og-outlined.svg")
og_sub_d=$(xmllint --xpath "string((//*[local-name()='path'])[2]/@d)" "$work/og-outlined.svg")

{
    echo '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630" role="img" aria-label="legion - Quota-aware routing for coding swarms">'
    echo "<rect width=\"1200\" height=\"630\" fill=\"$dark_bg\"/>"
    echo '<g transform="translate(72 115) scale(0.78125)">'
    sed '1d;$d' legion-mark-dark.svg
    echo '</g>'
    echo "<rect x=\"515\" y=\"344\" width=\"580\" height=\"1\" fill=\"$bone\" opacity=\"0.25\"/>"
    echo "<path fill=\"$bone\" d=\"$og_title_d\"/>"
    echo "<path fill=\"$bone\" opacity=\"0.75\" d=\"$og_sub_d\"/>"
    echo '</svg>'
} > og-card.svg
xmllint --noout og-card.svg

render_svg og-card.svg 1200 630 "$work/og-card.png"
magick "$work/og-card.png" -strip og-card.png

echo "Built full goetics/legion asset bundle successfully."
