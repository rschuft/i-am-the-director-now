<!-- Starting image, Generate (post-S13 S1, the Owner's request of 2026-11-24): the prompt that makes a starting image with FLUX.2 [klein] from the Owner's words, with the picked cast actors' pictures as reference images. No director request composes this file; the starting-image job fills it in (imagegen/start_prompts.py). Without actors the prompt is the Owner's text alone. With actors the wording follows this repository's model guide (config/guidance/models/flux2-klein.md: inputs named "image 1", "image 2" in order; say which picture each element comes from) and the reference-sheet template's identity phrasing. Post-S13 S1b: S1's first version ("The people in this picture are the people shown in image 1 ...") put the actor in the picture two or three times in 4 of 4; this wording (S1b's W1: the count named once per actor, the reference picture stated to be identity only) passed the predeclared measurement, the actor once in 4 of 4 and identity S >= T in 4 of 4 (dev/start_s1/RESULTS.md, section S1b). Sources, as summarized in that model guide: BFL "FLUX.2 Prompting Guide" https://docs.bfl.ai/guides/prompting_guide_flux2 and "Multi-Reference Editing" https://docs.bfl.ml/guides/prompting_editing_multi_reference.md , model card https://huggingface.co/black-forest-labs/FLUX.2-klein-4B (all accessed 2026-11-23 for those guides). -->
<!--
How this file works (imagegen/start_prompts.py): the lines below are joined with one space. A line that starts with
[actors] is used only when cast actors are sent (one picture each), [no-actors] only when not, and [each-actor] once
per actor, in order. Placeholders: {text} (the Owner's description), {photos} (the actors' pictures, e.g. "image 1
and image 2"), {cast} (who is in which picture, e.g. "image 1 shows Wren"), {count} (how many actors: "one person",
"two people"); in an [each-actor] line also {name} (the actor's name) and {picture} (the actor's picture, e.g.
"image 1"). Override: a file at the same path under <config dir>/guidance/ (an empty override is not used).
-->
{text}
[each-actor] Exactly one person in this picture is {name}, the person shown in {picture}.
[actors] Each reference picture ({photos}) shows identity only, not another person to place in the scene: keep each person's face, hair, skin tone, age and build exactly as in their picture.
[actors] Show them in the scene described above, in its own setting and light.
