<!-- Task guide: video direction (the LTX action prompt). NOT WIRED: the director system prompt (config/director.system.default.md) and how directions are written for LTX are unchanged by post-S13 PE; a video evaluation decides. Source: Lightricks "Prompting Guide" https://docs.ltx.io/open-source-model/usage-guides/prompting-guide (accessed 2026-11-23); this repository's dev/darkness_dc and dev/anchor_lp RESULTS.md. -->
Writing a good action for the next shot:
- Start from what the picture shows now and describe what happens, in order, in the present tense.
- End the action in a clear, visible pose, such as facing the camera, so the next shot can start from it.
- Keep the user's requested change separate from what you observe; describe a camera move only when the user asks for one.