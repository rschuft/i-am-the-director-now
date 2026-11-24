<!-- Sheet view prompt template (post-S13 C2b): the edit prompt of every reference sheet view; no director request composes this file, the sheet job fills it in. Sources: Qwen EDIT_SYSTEM_PROMPT https://raw.githubusercontent.com/QwenLM/Qwen-Image/main/src/examples/tools/prompt_utils.py (human edits keep the person's core visual consistency: age, hairstyle, outfit) and BFL "Multi-Reference Editing" https://docs.bfl.ml/guides/prompting_editing_multi_reference.md (name each input picture's role; describe what is wanted, not what is not), both accessed 2026-11-23 and summarized in config/guidance/models/qwen-image-edit.md and flux2-klein.md; dev/cast_l1c, dev/cast_l2 and dev/sheets_c2b RESULTS.md. -->
<!--
How this file works (imagegen/sheet_prompts.py): it is the edit prompt of every reference sheet view. The lines below
are joined with one space. A line that starts with [outfit] is used only when a separate outfit picture is sent,
[no-outfit] only when not, [pose] only when a pose guide is sent last, [no-pose] only when not. Placeholders: {view}
(the view's own file, tasks/sheet-views.<view>.md), {photos} (every picture of the actor), {face} (the face picture),
{outfit} (the outfit picture, or the face picture when there is none), {guide} (the pose guide); they become the
model's own names ("Picture 1" for Qwen-Image-Edit, "image 1" for FLUX.2 [klein]). With the camera-angle LoRA the app
puts the LoRA's own words for the view first. Override: a file at the same path under <config dir>/guidance/.
-->
A character reference photo of the person in {photos}: {view}.
It is exactly the same person as in {face}: the same face and facial features, the same age, the same skin tone and complexion, the same hairstyle and hair colour.
[outfit] The same body and clothes as in {outfit}: the same build, body shape and proportions, and exactly the same garments, colours, patterns, shoes and accessories.
[no-outfit] The same build and body shape, and exactly the same garments, colours, patterns and accessories as in {face}.
[pose] Take only the pose, body direction and framing from the grey mannequin in {guide}, and draw the person in its place.
Change only the pose, the camera angle and the framing; the person is alone in front of a plain light-grey seamless studio background, in soft, even studio lighting.
Photorealistic, sharp focus.
