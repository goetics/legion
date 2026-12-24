#!/usr/bin/env bash
# After build.sh, generate review-only plates. Optional historical study stays local.
set -euo pipefail
cd "$(dirname "$0")/../artifacts/production"
export XDG_CACHE_HOME="$PWD/cache" INKSCAPE_PROFILE_DIR="$PWD/inkscape"
assets=../../assets
font=Liberation-Serif
sheet() {
    local bg=$1 fg=$2 label=$3 width=$4 height=$5
    magick -background "$bg" -fill "$fg" -font "$font" -pointsize "$height" -gravity center \
        -size "${width}x$((height * 2))" "label:$label" miff:-
}
magick "$assets/source/bursting-magistrate.png" -gravity center -background white -extent 1400x1400 source.png
magick "$assets/legion-master.png" -background white -flatten master.png
magick vector-light.png -background white -flatten lampblack.png
magick vector-dark.png -background '#0D1117' -flatten bone.png
names=(Source Master 'Light SVG' 'Dark SVG')
plates=(source master lampblack bone)
if [[ -f historical.png ]]; then
    magick historical.png -gravity center -background white -extent 1400x1400 study.png
    names+=('Historical study')
    plates+=(study)
fi
for i in "${!plates[@]}"; do
    plate=${plates[i]}
    bg=white fg='#1A1918'
    if [[ $plate == bone ]]; then bg='#0D1117' fg='#E8E4DA'; fi
    sheet "$bg" "$fg" "${names[i]}" 1400 44 | magick miff:- "$plate.png" -append "full-$i.png"
    sheet "$bg" "$fg" "${names[i]}" 240 19 | magick miff:- \( "$plate.png" -filter Lanczos -resize 240 \) -append "readme-$i.png"
done
magick full-[0-3].png ${plates[4]:+full-4.png} +append full.png
magick readme-[0-3].png ${plates[4]:+readme-4.png} +append readme.png
magick full.png -resize 60% contact-sheet.png

# Matched 2x details, in the same order as the full plate.
for region in faces:740x260+345+80 chest:290x225+543+380 hands:430x200+440+590 \
              talons:300x190+980+330 cloth:310x230+422+823 tail:395x350+925+732; do
    files=()
    for plate in "${plates[@]}"; do
        magick "$plate.png" -crop "${region#*:}" +repage -resize 200% "crop-$plate.png"
        files+=("crop-$plate.png")
    done
    magick "${files[@]}" +append "detail-${region%:*}.png"
done

for mode in light dark; do
    for n in 512 240 64 32 16; do
        inkscape "$assets/legion-mark-$mode.svg" --export-width="$n" \
            --export-filename="$mode-$n.png" 2>inkscape.log
    done
    colors=(FFFFFF FCFBF7)
    if [[ $mode == dark ]]; then colors=(0D1117 0A0A0A); fi
    for color in "${colors[@]}"; do
        magick -background "#$color" -gravity center "$mode-512.png" "$mode-240.png" \
            "$mode-64.png" "$mode-32.png" "$mode-16.png" \( "$mode-32.png" -sample 128 \) \
            \( "$mode-16.png" -sample 128 \) +append -alpha remove -alpha off "$color.png"
    done
done
magick FFFFFF.png FCFBF7.png 0D1117.png 0A0A0A.png -append surfaces.png
magick \( light-512.png -fill '#E8E4DA' -colorize 100 \) dark-512.png +append -background '#0D1117' -alpha remove polarity.png
