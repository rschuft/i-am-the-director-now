# Fixture image provenance

Both images are photographs dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (Creative Commons Zero, Public
Domain Dedication), as stated on their Wikimedia Commons file pages (license metadata read via
the Commons API on 2026-11-17: `LicenseShortName = CC0`, `AttributionRequired = false`). Both were
published on Unsplash during its CC0 period and imported to Commons with the Unsplash source link.
Credit is given below as a courtesy.

| File | Use | Commons file page | Author | Original upload | Unsplash source |
|---|---|---|---|---|---|
| `person_beside_table.jpg` | continuation: person at a nearly empty table ("set the table") | https://commons.wikimedia.org/wiki/File:Woman_in_empty_restaurant_(Unsplash).jpg | Frank Marino (2017-03-05) | 4610x3073, Commons SHA-1 `74d49c2a4e9add16e4a71b8456dee0128963be80` | https://unsplash.com/photos/ZkcoadIaCzE |
| `portrait.jpg` | reference bootstrap: portrait subject | https://commons.wikimedia.org/wiki/File:Man_with_a_white_beard_and_glasses,_by_Angelina_Litvin,_2015-10-05_(Unsplash).jpg | Angelina Litvin (2015-10-05) | 3648x5472, Commons SHA-1 `01ae42fc494d2a340fd5001992cfc13ff6e4bae6` | https://unsplash.com/photos/52R7t7x8CPI |

## Derivation

Each file is the Commons 960 px thumbnail of the original, downscaled with FFmpeg 8.0.1
(`-vf scale=640:-2:flags=lanczos` / `scale=-2:640:flags=lanczos`, `-map_metadata -1 -q:v 3`),
so the long side is 640 px and source metadata is stripped.

| File | Size | SHA-256 |
|---|---|---|
| `person_beside_table.jpg` | 640x426 | `44d677cb1a9db7f1991a9f818c356578e56c9e59bbc3c056ac1804449ab9a51d` |
| `portrait.jpg` | 426x640 | `a03d296aad5e10d327b3c04e8b096a4020672b0dc884d059094bb251d207b0ed` |
