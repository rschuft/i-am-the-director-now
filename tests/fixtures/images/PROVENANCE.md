# Fixture image provenance

Both images show fictional people. They were generated on 2026-11-30 (post-S13 W48b) on the maintainer's PC by the
app's own image model through the app's own code: the starting image's *Generate* (`imagegen/start_jobs.py`,
`StartImageRunner.start("generate", ...)`) on a scratch state root, with no cloud or hosted service. They replace two
CC0 photographs of real people that earlier commits used; the history rewrite of 2026-11-30 (W50) removed those
photographs from every commit, so the history no longer holds them.

| | |
|---|---|
| Model | FLUX.2 [klein] 4B (`black-forest-labs/FLUX.2-klein-4B` @ e7b7dc27f91deacad38e78976d1f2b499d76a294, Apache-2.0), the app's `flux2-klein-4b` download |
| Pipeline | diffusers `Flux2KleinPipeline` (`imagegen/driver.py`), text to image, no reference picture, no LoRA |
| Sampling | the app's klein recipe: 4 steps, guidance 1.0; rendered at 1344x784, then scaled by the app to the 1536x896 scene size |
| Seed | 20261125 (`start_jobs.seed_for("generate", 0)`, the first attempt) for both |

Prompts (the Generate words; without cast actors the prompt is the words alone, `config/guidance/tasks/start-generate.md`):

- `portrait.jpg`: "A photorealistic head-and-shoulders portrait photograph of an elderly man with a full white beard,
  a white moustache and round glasses, looking straight at the camera with a calm expression, in front of a plain light
  grey wall, soft even daylight, sharp focus on his face. No text, no logos."
- `person_beside_table.jpg`: "A photorealistic photograph of a young woman with long dark hair wearing a light grey
  hooded parka, sitting beside a nearly empty round wooden table in a dim, quiet cafe, her face turned toward the
  camera, warm light from a window, only a small glass of water on the table. No text, no logos, no signs."

## Derivation

Each 1536x896 result was cut with Pillow (`crop`, then `resize` with Lanczos) to the size the tests used before, and
saved as JPEG (quality 90, optimized, no metadata):

- `portrait.jpg`: the box (470, 0, 1067, 896) around the face, scaled to 426x640;
- `person_beside_table.jpg`: the box (336, 97, 1536, 896), which leaves out the street seen through the window,
  scaled to 640x426.

The app's face detector (YuNet, `cast/faces.py`) finds one face in each: (43, 68, 322x430, score 0.92) in the
portrait and (273, 24, 91x127, score 0.93) beside the table.

| File | Size | SHA-256 |
|---|---|---|
| `person_beside_table.jpg` | 640x426 | `c3340fd0ff6a527d9ecce897294be7cc4b0b6a7500ba80527464fa579b534f71` |
| `portrait.jpg` | 426x640 | `602b56fae4280d79d1968bb1f429952972c4f244c2ac5508f23d063e66c608f2` |
