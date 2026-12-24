#!/usr/bin/env bash
# Run from any directory. Only derived files and proof renders are written.
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
work=../artifacts/production
mkdir -p "$work"
work=$(realpath "$work")
export XDG_CACHE_HOME="$work/cache" INKSCAPE_PROFILE_DIR="$work/inkscape"
source_file=source/bursting-magistrate.png
echo "545451695d26f162b15c87ba8fdc9fe4df480092452141a14ebd5e13930c5303  $source_file" | sha256sum -c -
bone='#E8E4DA'
black='#1A1918'
background='#0D1117'

# Center the untouched 1254 px engraving. Discard paper noise near white.
magick "$source_file" -colorspace Gray -gravity center -background white -extent 1400x1400 \
    -white-threshold 97% -depth 8 -strip "$work/paper.png"
magick "$work/paper.png" -negate "$work/light.png"
# Flood the page and the two enclosed openings beside the right sleeve.
# Isolate the filled silhouette and add a narrow keyline outside it.
magick "$work/paper.png" -threshold 77% -fill gray50 \
    -draw 'color 0,0 floodfill color 895,590 floodfill color 1005,429 floodfill' \
    -alpha off -fill black -opaque white -threshold 25% -negate "$work/hull.png"
magick "$work/hull.png" -morphology Dilate Disk:3 "$work/hull.png" \
    -compose MinusSrc -composite "$work/rim.png"
magick "$work/paper.png" "$work/hull.png" -compose Multiply -composite \
    "$work/rim.png" -compose Lighten -composite -depth 8 "$work/dark.png"

tint() {
    magick -size 1400x1400 "xc:$1" "$2" -alpha off -compose CopyOpacity -composite \
        -strip -depth 8 "PNG32:$3"
}
tint '#000000' "$work/light.png" legion-master.png
tint "$black" "$work/light.png" legion-mark-light.png
tint "$bone" "$work/dark.png" legion-mark-dark.png

# Potrace's y axis points up. Keep every compound path and its counters.
trace() {
    local mode=$1 color=$2 dest=$3 factor=$4 threshold=$5 corner=$6 tolerance=$7
    local side=$((1400 * factor)) scale
    scale=$(awk -v n="$side" 'BEGIN {printf "%.15f",512/(10*n)}')
    local -a contrast=()
    if ((factor > 1)); then contrast=(-unsharp 0x2+1.7+0.035); fi
    magick "$work/$mode.png" "${contrast[@]}" -filter Catrom -resize "${side}x${side}" -threshold "$threshold" \
        -negate pbm:- | potrace -s -t 2 -a "$corner" -O "$tolerance" \
        --turnpolicy minority -o "$work/trace.svg"
    {
        echo '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512" role="img" aria-label="Legion">'
        echo "<g fill=\"$color\" fill-rule=\"evenodd\" transform=\"translate(0 512) scale($scale -$scale)\">"
        sed -n '/^<path /,/^<\/g>/p' "$work/trace.svg"
        echo '</svg>'
    } > "$dest"
    xmllint --noout "$dest"
}
render() {
    inkscape "$1" --export-width="$2" --export-filename="$3" 2>"$work/inkscape.log" || {
        cat "$work/inkscape.log" >&2
        exit 1
    }
}
trace light "$black" "$work/control.svg" 1 50% 1 0.2
trace light "$black" legion-mark-light.svg 3 50% 0.8 0.1
trace dark "$bone" legion-mark-dark.svg 3 50% 0.8 0.1
render "$work/control.svg" 1400 "$work/control.png"
for mode in light dark; do
    render "legion-mark-$mode.svg" 1400 "$work/vector-$mode.png"
done

# Use the installed font at build time only. Extract the two outlined labels.
cat > "$work/labels.svg" <<'LABELS'
<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630">
<text x="510" y="320" font-family="Liberation Serif" font-size="148">legion</text>
<text x="510" y="403" font-family="Liberation Serif" font-size="36">Quota-aware routing for coding swarms</text>
</svg>
LABELS
fc-match 'Liberation Serif' | grep -q LiberationSerif
inkscape "$work/labels.svg" -T -l -o "$work/outlined.svg" 2>"$work/inkscape.log"
outline() {
    xmllint --xpath "string((//*[local-name()='path'])[$1]/@d)" "$work/outlined.svg"
}
test "$(xmllint --xpath "count(//*[local-name()='path'])" "$work/outlined.svg")" = 2
{
    echo '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630" role="img" aria-label="Legion — Quota-aware routing for coding swarms">'
    echo "<rect width=\"1200\" height=\"630\" fill=\"$background\"/>"
    echo '<g transform="translate(70 125) scale(0.7421875)">'
    sed '1d;$d' legion-mark-dark.svg
    echo '</g>'
    echo "<path fill=\"$bone\" d=\"$(outline 1)\"/>"
    echo "<path fill=\"$bone\" opacity=\"0.75\" d=\"$(outline 2)\"/>"
    echo '</svg>'
} > og-card.svg
render og-card.svg 1200 "$work/card.png"
magick "$work/card.png" -strip og-card.png
