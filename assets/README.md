# The Bursting Magistrate

Legion’s seven occupants share a single coat. The two human hands are still trying to fasten it.

| File | Use |
|---|---|
| [Approved source](source/bursting-magistrate.png) | Original 1254 × 1254 PNG, byte-for-byte archival copy |
| [Transparent master](legion-master.png) | 1400 × 1400, black ink with source coverage, no resampling |
| [Light SVG](legion-mark-light.svg) · [Dark SVG](legion-mark-dark.svg) | 512-unit path-only illustrations for the 240 px README and scalable web use |
| [Light PNG](legion-mark-light.png) · [Dark PNG](legion-mark-dark.png) | 1400 × 1400 transparent rasters for fine detail and raster-only clients |
| [Social SVG](og-card.svg) · [Social PNG](og-card.png) | 1200 × 630 with outlined serif lettering |

## Conversion

Run from the repository root on Linux. The tools used were Bash, GNU coreutils, awk, sed, grep, ImageMagick 7.1.2-36, Potrace 1.16, Inkscape 1.4.4, xmllint, Fontconfig and Liberation Serif. No application dependencies or network access are required.

```sh
bash assets/build.sh
bash assets/proof.sh
```

The build verifies the source checksum before replacing generated files. Keep the source fixed. The two flood-fill coordinates depend on the approved pose. The proof script writes review plates to the ignored directory `artifacts/production/`. It includes a fifth column if the separate optional `historical.png` study is present there. The study is never a build input.

For a repeatability check, record `sha256sum assets/*.svg assets/*.png` before rebuilding and check the saved list with `sha256sum -c`. Font or renderer updates can change the output. Run `UV_OFFLINE=1 make check` with the development environment synced. From an adjacent ars checkout run the following against the organization brand file.

```sh
uv run ars verify-assets --brand ../.github/BRAND.md --assets-dir ../legion/assets --slug legion
```

The full bundle check reports both missing favicon files. Compact marks are deferred. No favicon placeholders or validator changes are part of this release.

## Fidelity

The master centers the original on a larger canvas, drops near-white paper noise above 97% and records grayscale ink coverage in alpha. The margins are about 5.6% vertically and 7% horizontally. No anatomy was redrawn. Use the PNGs for the closest reproduction of the fine shading on the owl, hands and cloth.

The dark version uses the same drawing. It retains light cuts inside the silhouette, keeps the coat and pupils dark and adds a three-pixel bone keyline around exposed edges. Direct recoloring reverses the facial lighting and turns the black coat white.

The SVGs use one solid ink each. Local contrast precedes 3× interpolation, a hard 50% threshold and Potrace with a two-pixel speck cutoff on the trace grid. The output preserves the facial expressions, teeth, talons and torn seams. Some faint strokes on the knuckles and coat become shorter or more sharply separated. The vectors cannot reproduce every intermediate ink coverage value in the raster.

At 1400 px the mean absolute alpha difference from the corresponding PNG was 3.76% for light and 3.80% for dark over the whole canvas. The native-resolution light trace measured 4.87%. These measurements supplement inspection of the detail crops.
