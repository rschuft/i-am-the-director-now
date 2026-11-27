<!-- Starting image, Fit (post-S13 S1, the Owner's request of 2026-11-24): the edit prompt that fills the empty margins of a photo fitted into the scene's shape. No director request composes this file; the starting-image job fills it in (imagegen/start_prompts.py). Wording follows this repository's model guides (config/guidance/models/flux2-klein.md, qwen-image-edit.md: plain concrete sentences, the main change first, positive phrasing because "no" tends to draw what it names) and the reference-sheet template's "keep exactly" phrasing; it is a first version, judged by the predeclared measurement dev/start_s1/PREDECLARED.md. Sources, as summarized in those model guides: BFL "FLUX.2 Prompting Guide" https://docs.bfl.ai/guides/prompting_guide_flux2 and "Single-Reference Editing" https://docs.bfl.ml/guides/prompting_editing_single_reference.md , Qwen EDIT_SYSTEM_PROMPT https://raw.githubusercontent.com/QwenLM/Qwen-Image/main/src/examples/tools/prompt_utils.py (all accessed 2026-11-23 for those guides). -->
<!--
How this file works (imagegen/start_prompts.py): the lines below are joined with one space. Placeholders: {image} (the
photo on its canvas: "image 1" for FLUX.2 [klein], "Picture 1" for Qwen-Image-Edit) and {sides} ("left and right" or
"top and bottom"). Override: a file at the same path under <config dir>/guidance/ (an empty override is not used).
-->
<!-- Post-S13 W1e: the style follows the picture (a starting image may be a photograph or artwork): "picture" for
"photograph" and "the same style as {image}" for a fixed "Photorealistic.". -->
{image} is a picture placed on a plain grey background, with grey bands at the {sides}.
Replace the grey bands with the rest of the same scene, continuing the picture outward to the edges of the canvas: the same place, the same ground, walls or landscape, the same light, colours, focus and camera.
Keep everything inside the picture exactly as it is, and make its edges invisible, so that the result is one seamless picture.
Each person in {image} appears exactly once, where they are now.
The same style as {image} throughout.
