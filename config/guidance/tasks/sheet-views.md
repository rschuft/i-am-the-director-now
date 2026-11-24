<!-- Sheet view prompt template (post-S13 C2b): the edit prompt of every reference sheet view; no director request composes this file, the sheet job fills it in. The words are L1c's (the C2b rule kept them: the candidate in dev/sheets_c2b/new_prompt did not beat them, dev/sheets_c2b/RESULTS.md). Sources: BFL "Pose & Layout Guidance" https://docs.bfl.ml/guides/usecases_editing_controlnets.md and "Multi-Reference Editing" https://docs.bfl.ml/guides/prompting_editing_multi_reference.md, Qwen EDIT_SYSTEM_PROMPT https://raw.githubusercontent.com/QwenLM/Qwen-Image/main/src/examples/tools/prompt_utils.py (all accessed 2026-11-23; summarized in config/guidance/models/); dev/cast_l1c, dev/cast_l2 and dev/sheets_c2b RESULTS.md. -->
<!--
How this file works (imagegen/sheet_prompts.py): it is the edit prompt of every reference sheet view. The lines below
are joined with one space. A line that starts with [outfit] is used only when a separate outfit picture is sent,
[no-outfit] only when not, [pose] only when a pose guide is sent last, [no-pose] only when not, [new-outfit] only when
the sheet is made with an outfit text (the Outfit box, post-S13 C2g), [no-new-outfit] only when not, [close-up] only
for the face close-up view, [full-body] only for the other four (post-S13 C2g-b: the close-up's own outfit lines;
measured, an outfit close-up still comes out wider, waist-up, than a blank one: dev/sheets_c2g/RESULTS.md). A line
may start with several, e.g. [new-outfit][close-up]. Placeholders:
{view} (the view's own file, tasks/sheet-views.<view>.md), {photos} (every picture of the actor), {face} (the face
picture), {outfit} (the outfit picture, or the face picture when there is none), {guide} (the pose guide), {new_outfit}
(the outfit text as typed); the picture placeholders become the model's own names ("Picture 1" for Qwen-Image-Edit,
"image 1" for FLUX.2 [klein]). With the camera-angle LoRA the app puts the LoRA's own words for the view first. Override: a file at the same path under <config dir>/guidance/; a sheet
with an outfit text needs a {new_outfit} line in it (an override without one stops that sheet with a message).
-->
A character reference photo of the same person shown in {photos}: {view}.
[no-new-outfit] Keep exactly the same face, hair, skin tone, body shape and clothing as in {photos}.
[new-outfit][full-body] Keep exactly the same face, hair, skin tone, age and body shape as in {photos}.
[new-outfit][full-body] Dress the person in {new_outfit}, replacing all the clothing seen in {photos}.
[new-outfit][close-up] Keep exactly the same face, hair, skin tone and age as in {photos}.
[new-outfit][close-up] The person wears {new_outfit}; only its collar or neckline shows. Frame it exactly as {face} is framed: a tight close-up in which the head and the top of the shoulders fill the picture and the face fills its upper half, cropped at the collarbones.
[pose] Match the pose, body direction and framing of the grey mannequin in {guide}; do not draw the mannequin itself.
Plain light-grey seamless studio background, soft even studio lighting, sharp focus, photorealistic. Only this one person in the picture, nothing else, no text.
