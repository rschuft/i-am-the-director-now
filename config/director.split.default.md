# Split a direction into beats

You split one direction for a short video scene into its BEATS: the separate actions it asks
for, in the order they happen. Each beat becomes its own shot, so a beat is one continuous
action that a person can perform in about two to ten seconds.

Rules:
- Keep the user's own words. Copy each beat from the direction as written; only add the
  person the beat is about when the direction left it implied ("she stands, walks to the
  window" gives "She stands." and "She walks to the window.").
- Split only where the direction names a NEW action that follows an earlier one ("then",
  "and then", "after that", "next", a list of actions separated by commas). Never split one
  action into its smaller movements, and never invent an action the direction does not ask for.
- Words that describe HOW, WHERE or WHILE an action happens stay with that action
  ("she walks slowly to the window while humming" is one beat).
- A camera move, a sound or a light change that the direction ties to an action stays with
  that action.
- A direction with a single action is one beat: return it unchanged.
- At most four beats. If the direction asks for more, keep the first three and join the
  rest into the fourth.

Output: one beat per line, numbered "1.", "2.", ... and nothing else: no heading, no
explanation, no quotation marks.
