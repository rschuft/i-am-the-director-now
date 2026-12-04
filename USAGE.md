# Using I Am the Director Now

How to start the app, make and direct a scene, and stop it. Setup is in the [README](README.md); what the app can do
is in [FEATURES.md](FEATURES.md).

- [Start and stop](#start-and-stop)
- [Your first scene](#your-first-scene)
- [Directing](#directing)
- [Writing directions that work](#writing-directions-that-work)
- [End pictures](#end-pictures)
- [Storyboard](#storyboard)
- [References](#references)
- [The Cast and LoRAs](#the-cast-and-loras)
- [Scenes and History](#scenes-and-history)
- [Settings](#settings)
- [Models the app downloads when something needs them](#models-the-app-downloads-when-something-needs-them)
- [Storage and cleanup](#storage-and-cleanup)
- [Troubleshooting](#troubleshooting)

## Start and stop

From the clone's folder, in PowerShell 7:

```powershell
pwsh -NoProfile -File scripts\start.ps1          # then open http://127.0.0.1:8765/
pwsh -NoProfile -File scripts\start.ps1 -Open    # ... and open it in the default browser
```

- `-Port <n>` uses another port; `-NoOverrides` ignores your own model files for one run.
- The start first checks, locally and offline, whether the installation is missing or out of date. When it is, the
  start runs setup first (without the models), then starts the app. It changes nothing while the app or another
  program from the clone runs, and says what to do.
- The console prints `... is ready at http://127.0.0.1:8765/` once the director is ready.
- The video model loads when the first segment needs it, not at launch. That segment's progress says *loading the
  video model…*, and it takes longer than the ones after it.

**Stop** with **Ctrl+C** in the console (it prints `Stopped.`), or close the console window. Closing the browser tab
does not stop the app. Everything already made is kept: after the next start the scene plays again and the next
direction continues it. A direction that was being made when the app stopped runs again after the next start.

## Your first scene

1. **Choose a starting image.** The panel shows the part the scene keeps. Choose how the scene begins:
   - **Fill** (the default): the photo is cut to the scene's shape around the faces. Drag, or use the arrow keys, to
     choose another part.
   - **Fit**: the whole photo, with the sides filled by **Blurred sides** or **Outpaint** (the image model paints
     them; *Fill again* tries another).
   - **Generate**: no photo. Describe the picture, and the image model makes it, with any actors you pick.

   A picture made by *Fit* or *Generate* is kept as the next new scene's starting picture: it is still there when you
   close the panel or restart the app (with your *Generate* words and actors), and *Remove* under it clears it.
2. **Describe the opening action** (optional), such as "she sits down at the table". It starts from your image and
   cannot change the place or the look. Leave it blank and the image itself opens the scene. With an action, you can
   also set an [end picture](#end-pictures) for the opening.
3. Press **Start scene**: the image, the action and the end picture go together.
4. **If the opening fails**, **Start again** opens a new scene from the same image, words and settings. From a
   storyboard it reads **Start again (3 beats)** and continues the storyboard too.

## Directing

Type what happens next and press **Enter** or **Direct →**. The scene keeps playing while the next segment is made,
and joins it without a gap.

- **The direction box** takes several lines: **Enter** sends, **Shift+Enter** starts a new line.
- **The queue**: directions wait under the bar (up to eight) and are made in the order you typed them. **Remove** takes
  one out; **Stop** clears every waiting direction (the segment being made still finishes). If a direction fails, the
  queue waits for you: **Retry** makes it again, **Remove** skips it. A direction cut off by a crash of the video worker
  runs again by itself.
- **Camera…** adds a camera sentence ("The camera slowly pushes in.") on its own line at the end of the box, to edit or
  keep.
- **Cast lines**: adding an actor under *Cast in this scene* adds "<Name> walks into the scene." to the box, and
  removing one adds "<Name> leaves the scene.". Undo the change before sending and its line goes again, as long as you
  have not edited it. Nothing is sent until you send the direction.
- **Director on/off**: on, the director writes the video prompt from your words; off, your words go to the video model
  as typed, their lines joined into one paragraph (with a period added where a line has none). It starts on, or off on
  a PC with little memory (see [Smaller PCs](README.md#smaller-pcs)). Your last choice is kept in this browser.
- **End picture…** (under the box): the picture the segment ends on. See [End pictures](#end-pictures).
- **Storyboard** plans several segments ahead in pictures. See [Storyboard](#storyboard).
- **New scene** starts over with another image.

**Under the picture**: Pause (or the space bar), Replay, the numbered segments, *Repeat scene* (the whole scene loops
while it grows) or *Repeat segment*, *Export scene* (one MP4, joined as the player plays it), sound and full screen.

## Writing directions that work

With the director on, a small language model on the CPU reads your words, the last frame and the scene description
(who is in the scene, how they look, the place and the light), and writes the prompt for the video model. These are
the things it does with your words, and what that means for how you write them.

- **Describe what is seen happening next, in order.** "She pours the wine, then sets the bottle down." The director
  keeps the steps you write, in your order, and adds none of its own. A direction is one segment, however many steps
  it has: for a longer chain, send several directions (they wait in the queue) or turn on *Split directions into parts*
  in *Settings* > *General*, which makes one segment per action, up to four.
- **Short directions are fine.** For "set the table", the director works out from the picture who does it and how.
- **Say who does what to whom.** The director keeps the person who acts and the person who receives the action as your
  words give them. Use the names of your [references](#references) and actors.
- **People come in or leave only when you say so.** Say what a newcomer looks like if it matters; otherwise the director
  gives each newcomer an ordinary look that differs from everyone else's. Asking someone to leave does not always take
  them out of the frame; the director plans the exit more often when your words say they go out of the frame ("she
  gets up and walks out of the frame") than for a bare "she leaves": it planned 23 of 25 measured exits whose words
  said so, against 36 of 55 otherwise, and 63 of 80 in a later measurement of all of them. Once the director plans an
  exit, the scene description it keeps for the next directions usually leaves that person out. The video model does not
  always carry the exit out (the person left the frame in 12 of 18 measured exit renders); when the last frame still
  shows them, the next direction goes by that frame.
- **Ask for a new look or new light in words**, such as "he puts on a red scarf" or "the light slowly dims". The
  director shows the change happening. The scene description it keeps for the next directions usually takes in a
  new light, a new hairstyle or something put on (43 of 50 measured), but rarely something taken off: a coat or
  glasses taken off stay in it (a removal alone: 0 of 40 measured), and the next direction may bring them back. To
  change a removed item for good, ask for the new look as well ("she takes off her coat and puts on a green
  cardigan"): the removal is then taken in more often (5 of 20). The opening action is the exception: it
  cannot change the place or the light, so start from an image that shows them. A direction that changes the scene
  (a look, the light, who is in it or the place) renders without the scene's earlier frame as a guide, because that
  frame would undo the change, so a face can drift in that segment; an actor from the [Cast](#the-cast-and-loras) with
  a trained video LoRA is still rendered with that identity LoRA there and keeps their trained look. That segment's
  last frame then guides the segments after it. Now and then the director takes a direction that changes no look as a
  look change, mostly when the words have someone "look" somewhere on a close-up (5 of 170 measured), and that segment
  also renders without the earlier frame as a guide.
- **The camera stays still unless you ask.** Use *Camera…* or your own words ("the camera slowly pushes in") for a
  move or a new framing. *Handheld* does not make the camera shake: none of 16 measured shots with its words shook
  (8 through the director, which kept the words in 4 of them, and 8 with the words sent as typed; two pictures, two
  directions, two seeds).
- **Show feelings as something visible.** Write the expression, posture or gesture you want to see: the director keeps
  them as you write them. A feeling given as a word stays in the prompt as that word, usually with a gesture the
  director picks, so "she frowns and crosses her arms" says more than "she is annoyed".
- **Expect quiet, natural sound.** The director adds no speech or music of its own and usually writes one subtle sound
  from the action or the place. Speech or music you ask for stays in the prompt.
- **Give slow, multi-step or leaving actions room.** The app predicts each segment's length from its prompt, up to the
  *Longest segment* (*Settings* > *General*), and the prediction is often too short for such actions: of 12 measured
  renders of slow, multi-step, travelling and leaving actions (two pictures, two seeds), 3 were cut short before the
  action finished. Asking the director to say how long the action takes did not help: it rarely did, and it judged these
  actions as short as the prediction (2-5 s). With *Predict length from the prompt* off, every segment is the *Longest
  segment*: at 20 s 9 of the 12 finished (8 at the predicted length), but the video model paces an action to the length
  it is given, so it stretches the action, waits before starting, or finishes early and adds actions nobody asked for (4
  of 12, such as walking back in after leaving). So keep predicting on for short actions; for a long one, turn it off
  and set the *Longest segment* to about how long the action takes, knowing that time left over gets filled.
- **With an end picture, describe the movement that leads to it.** See [End pictures](#end-pictures).
- **With the director off, your words are the whole prompt.** Write what the director would: who is in the shot and how
  they look, the place and the light, the action in order, the camera, and a sound.

If a segment comes out wrong, **Redo** it in the History (a new take), or change the words and try again.

## End pictures

An end picture is the picture a segment ends on. Set it, then send it with your words in one *Direct*: the director
sees both the last frame so far and the end picture, and the video is made toward it, ending exactly on it. The menu
under the box has four ways to set one:

- **Edit with the image model**: the image model changes the last frame so far, the starting image or this end picture
  from a short description, such as "she stands by the window". *Redo* tries another seed, *Use* takes it. If the
  face matters, ask for a closer framing: the image model keeps a small face less faithfully.
- **Generate with the image model**: a new picture from words, at the scene's size. It is kept as soon as it is made;
  *Use* takes it.
- **Upload a picture**.
- **Pick a frame** of any segment of the scene, or of a **Preview with the video model**: it makes the typed action
  once from the real start, never added to the scene, and takes about as long as a segment. A frame from a preview of
  the same words ends most naturally.

The thumbnail has *Change* and *Remove*; without an end picture a direction is made from its words alone.

**Describe the movement that leads to the end picture** ("she stands up, steps to the right of the rock and turns to
the camera"). The video moves only as far as the words ask: with little movement in them it stays put, and the end
picture fades in over the last second.

## Storyboard

A storyboard lets you plan the story in pictures, which take seconds each, and then make the video once, from a plan
you have already seen. It is a row of **beats**: each beat is what happens (the movement words, which the video model
gets) and its **end picture** (the moment the beat ends on, made by the image model).

- **Where**: *Storyboard* on the direction bar plans the current scene. *Storyboard…* in the starting-image panel plans
  a new scene from the image chosen there; while it is open, its beats are the opening's action.
- **Write, see, write the next**: the box at the end of the row shows the picture the next beat starts from. Type what
  happens and press Enter: the beat is added and its end picture is made. With the director on, the director first
  writes how the beat ends ("Ends on: …", shown on the card), and the image model makes the picture from that. With
  the director off, your words describe the end picture. You can type the next beat at once: its picture waits for the
  one before it.
- **One clear movement per beat**: each beat becomes one segment and is never split.
- **Fix a beat**: *Try again* makes another end picture from the same "Ends on"; the arrows under a picture step back
  through the beat's last five pictures. Click the words to change them, or *Edit* beside "Ends on" to describe the end
  yourself. *Upload a picture* on the card uses your own picture. *More* holds the other ways to set the end picture,
  *Suggest the movement*, *Duplicate*, *Insert a beat after* and moving a beat earlier or later.
- **Changing the story**: when an earlier picture changes, or beats are inserted, moved or deleted, a later picture
  made from the old one is marked on its card ("Made from …: remake it, or keep it"). It is never remade by itself.
- **A picture that is not done**: when an end picture was not finished (you went on with another scene, it failed,
  the app closed), its file is missing or changed, or the picture it was made from is gone (a deleted segment, a
  replaced starting picture), its card says so with *Remake*: the picture is made again from what the beat starts
  from now, with a new seed and the image model chosen now. Nothing is remade by itself. The direction bar's end
  picture says the same, with *Remake* (its edit again).
  *Delete* can be undone at once with *Undo*, until the next change.
- **Make the video (n beats)** says what starts and about how long the video model takes per 10 s of video on this PC,
  and sends nothing until you confirm. It names any beat whose end picture is not done: *Not yet* lets you remake it,
  *Make the video* makes it without one. The beats go, in order, into the direction queue, and each beat's video ends
  on its end picture. *Make the video from here* (under *More*) sends one beat and the ones after it. Each beat starts from
  the real last frame of the segment before it.
- **While it is made** each card says where its beat is ("In the video queue", "Video being made: about 20 s left",
  "Video made"). A waiting beat can still be edited or deleted; a beat being made cannot be changed, and a made one is
  duplicated to change it. When a beat's video fails, its card says what you can do.
- Made beats are segments in the History. *Redo segment N* on a made beat's card opens the same redo form as the
  History's.
- A new starting picture replaces the scene: its segment being made, and the previews and end pictures made for it
  that have not started, stop; an end picture the image model is already making is finished and kept on its card.
  Going on with another scene (*Continue Scene N*, below) stops them the same way.
- A storyboard is kept when you close the app, until you clear it (*Clear the storyboard*) or delete its scene.
- **Your pictures stay** until you remove them: an end picture you made for the next direction (and an edit you have
  not used yet), and the new scene's end picture, are kept when you go on with another scene, close the panel, start
  a new scene, restart the app or open a second tab. *Remove*, *Change*, *Use* (another picture), *Redo*, sending the
  direction with it, or deleting its scene removes it. An edit you closed reopens with your words and its picture. The
  end picture of a direction that failed or was stopped stays with it in the History, so *Retry* ends on it.

## References

**References** (below the bar) are up to five pictures of who is in the scene: four people and one background. The
director uses them to describe the scene; they do not hold a face in the video.

- Name a picture to use the name in directions. Pictures with the same name are one person. You can also add actors
  from the [Cast](#the-cast-and-loras) here. A change applies from the next segment.
- **Adding a picture**: after *Choose image* the row shows the picture before you press *Add*.
- **Pick the person**: the face detector looks at each picture. With one face it is chosen at once; with several, click
  the person the picture is for (until then the whole picture is used, so it never holds up a direction). With no face
  found, drag on the picture to draw a box around the person. You can change the pick or the box later.
- **Face & hair** (a switch beside each person, off by default): the director describes only the person's face, hair,
  age, build and glasses, never the clothes in the picture. The clothes then come from the scene or from your words.
  Use it when a picture's outfit should not come into the scene. With no face found it stays on, and the card says so.

## The Cast and LoRAs

**Cast** (top right) holds the people you reuse across scenes. Cast only people you have the right to use: yourself,
people who agreed, or fictional characters.

- **Add an actor** and **add photos**. The face detector proposes each crop; click the right face when there are
  several, or draw a box. The director drafts a caption for each crop; edit any of them.
- **Train LoRAs** (at least 8 captioned photos; 15 or more with varied angles are better) trains two LoRAs of the
  actor on this PC, one after the other: the **video LoRA** (for scenes), then the **picture LoRA** (for *Generate* and
  end pictures). Rendering pauses meanwhile, and the Cast shows which LoRA is training, its progress, about how long is
  left and what trains next. The video LoRA needs 28 GB of free video memory and 9 GB of free RAM, the picture LoRA
  18 GB of free video memory and 17 GB of free RAM, and both enough memory that Windows can still give (RAM plus the
  page file). The first training asks to download what it needs (see
  [the downloads table](#models-the-app-downloads-when-something-needs-them)); without enough free space there is no
  *Download*: free some in *Settings* > *Storage* first. Afterwards the Cast shows one line per LoRA, and *What the
  training learned* shows two pictures made with the same words (one training photo's description) and seed, without
  and with the picture LoRA; the picture with it always uses the LoRA at full strength (1.00), whatever the actor's
  *Picture LoRA* strength is. When the video LoRA fails or is cancelled, the picture LoRA does not train. When the
  picture LoRA fails or is cancelled, the new video LoRA is kept and the actor keeps the picture LoRA they had.
- **What a picture LoRA can and cannot do** (measured on this app's own test person): a LoRA learns what the training
  photos have in common, so when every photo shows the same clothes or the same kind of room, pictures with the LoRA
  tend to bring it back; varied photos (clothes, places, light, angles) help. Now and then the person's face also
  appears on a second person in the same picture (in one of six test scenes). Pictures with two or more actors who each
  have a picture LoRA have not been tested.
- **Train the picture LoRA** (for an actor who has a video LoRA) trains only the picture LoRA: the retry after a picture
  LoRA that failed, or a picture LoRA for an actor trained before the app made them. It needs 18 GB of free video
  memory.
- **Photo backgrounds** (under *Train LoRAs*, one setting for every actor; the picture LoRA follows it too:
  *Mask* trains the person cut out on plain grey, *Face and hair only* just the head on plain grey): *Mask* (the default) teaches the LoRA the
  person and not the places in the photos. *Face and hair only* teaches just the face and the hair, so the clothes in the
  photos do not come back in scenes; a photo without a face found in it, or with a face too small, is left out, and
  with fewer than 8 left *Train* asks for closer photos of the face. *Grey* and *Varied* replace the
  backgrounds; *Keep* trains the photos as they are.
- **Actors' photos for Generate**: *Cut out (the person on plain grey)*, the default, or *Original photos*.
- **Strength**: an actor's LoRA is used only in the segments that actor is in. Set its strength on the actor's card (a
  number from -10 to 10, saved on Enter or when you leave the field; *Reset* goes back to the LoRA's own value or 1.00).
  It applies from the next segment and stays when the LoRA is retrained. An actor with a picture LoRA (for the image
  model) has a second field under it, **Picture LoRA**: the same kind of number, 1.00 by default, 0 to leave it out. It
  applies from the next picture, in Generate with that actor, in end-picture edits in a scene the actor is in, and in
  the pictures for a new scene made while the actor is chosen in its panel (its end picture and its storyboard's
  pictures); it also stays when the LoRA is retrained.
- **Delete actor** asks first, then deletes the actor, their photos and the LoRAs trained for them: the video and the
  picture LoRA, and their earlier versions. *LoRAs without an actor* lists trained LoRAs whose actor is gone (a picture
  LoRA is marked *Picture LoRA*), with *Restore actor* and *Delete…*. *Restore actor* brings the actor back once with
  both of their LoRAs when both are listed; training a restored actor again retires the LoRAs they came back with, as
  for any actor. A picture LoRA whose actor is still in the cast is not restored (only a training gives an actor a
  picture LoRA); delete it when you no longer need it.
- **Your own LoRAs**: you can put LoRAs into the model folders yourself (see [docs/models.md](docs/models.md)). A LoRA
  without a role (a style LoRA, say) is used by every render while its switch is on. If scenes go wrong after you add
  one, switch it off.
- **A GGUF video model file**: a GGUF of LTX-2.5's distilled transformer (a smaller download of the same model, such as
  a community Q4_K file) can be used as the video model file. Put it in `.local\models\overrides\video\ltx-2.5\transformer\`
  (make the folders if they are not there), restart the app, and pick it under *Settings* > *Models* > *Video* >
  **Model file**; it applies from the next scene. The app expands it while the video model loads, so it needs as
  much memory as the official file and renders as fast; it saves disk space, not memory. A GGUF of another model,
  one with other tensors, or one in another folder is listed with the reason it is not used, and the official file
  stays in use. The app does not download GGUF files (see [docs/models.md](docs/models.md)).
- **A GGUF image model file**: a GGUF of FLUX.2 [klein]'s transformer (such as a community Q8_0 file) can take the
  place of the image model's transformer. Put it alone in `.local\models\overrides\image\flux2-klein-4b\` (make the
  folders if they are not there; your klein LoRAs may stay beside it in `lora\`) and restart the app; the next picture
  uses it. The rest of the image model (text encoder, VAE and so on) stays the installed one (without it the GGUF is
  listed with that reason). *Settings* > *Models* > *Image* shows the file as the model's transformer. It needs as much memory as
  the official files and makes pictures as fast; a GGUF of another model or one with other tensors is listed with the
  reason it is not used, and the installed model stays in use.

## Scenes and History

- **Scenes**: every scene you made. *Watch* opens another scene in the player: play it from any segment, export it,
  or **Continue Scene N** to direct it again. Its directions, history, takes and storyboard come back, and new
  segments continue from its last one. When something stops or changes, a short list says what first (the segment
  being made, the directions waiting, end pictures and previews being made, other model files than the scene opened
  with; an end picture you made and did not send stays with its scene and is there when you come back);
  otherwise it switches at once. A scene whose opening never finished, or whose last segment's file is missing on
  disk, says why it cannot be continued. The app restarts on the scene you were directing.
- **History**: each direction as typed, the prompt it was made with, what happened, and the video model and your own
  model files the scene used. A segment made with other model files than the scene's opening says so. Model files are
  the video model's files and the set of LoRA files: a LoRA added or taken away is a change; a strength is not, and
  neither is an actor's LoRA fused because the actor is in that segment. From here you can **Redo** a segment (a new take: the latest freely; an earlier one keeps
  its start and end, and only that segment is made again), switch takes, play from any segment, and **Delete** segments
  or entries. Every delete asks first and says what it frees.

## Settings

- **General**: the *Render size* for the next new scene (768×448 by default; larger is sharper and slower), the
  *Longest segment* (2-20 s, 20 s by default) and *Predict length from the prompt* (on by default: each segment's
  length is predicted from its prompt, see [Writing directions that work](#writing-directions-that-work);
  off: every segment is the longest), *Split directions into parts* (off by default), and **Show
  tips** (on by default), the short hints under the controls. It also shows whether this PC is signed in to Hugging
  Face, with *Sign in* and *Sign out*.
- **Models**: the **Video** tab shows the **Model file** (*Automatic* first), a **Text encoder** choice when there is
  one, the file's notes, and **LoRAs with this model file** (a switch and a strength each; switches are kept per model
  file). Everything else waits under **More**. Model files and switches apply from the next scene (or when you continue
  another scene); a video LoRA's
  strength from the next segment (the video model loads again, so that segment starts later), an image LoRA's from the
  next picture. The **Image** tab lists **Actors' picture LoRAs**: each actor's picture LoRA, whether it is used (or
  why not), and its strength, the same field as on the actor's card. It is checked against the image model each use
  loads: *Generate* the one picked for starting images, keyframe edits the first FLUX.2 [klein] found; when the two
  differ, the row says which use takes it and why the other does not.
- **Prompts**: edit the director's instructions; *Restore original* brings back the shipped text. An edit of the
  director's system prompt must keep its reply labels (`Changes:`, `Prompt:`, `People:`, `Place:`) and its
  `## Scene description task` section; an edit written for another form is kept but not used, and the card says so.
- **Storage**: see [Storage and cleanup](#storage-and-cleanup).

## Models the app downloads when something needs them

Everything that needs a model that is not on disk asks once: each model with its size and the free space of its drive,
and what *No* means. *Download* fetches and checks it (the bar at the top shows the progress, with *Cancel*; after a
failure, the reason and *Retry*), then what you asked for goes ahead. One download runs at a time, scenes keep playing
and rendering meanwhile, nothing half-downloaded is left in place, and nothing starts by itself after a restart.

For a gated model (LTX-2.5 and the parts made from it) the question shows an *Open license page* button. After
*Download* the app checks the access first: if this PC is not signed in, it asks for a Hugging Face access token (read
access is enough); if the license is not accepted yet, it says which one. *Check again* continues once it is fixed.

| When | Model | Yes | No |
|---|---|---|---|
| A new scene starts, or the app starts again with directions still waiting for this answer | the length model (4 MB) | the scene (or the waiting directions) goes ahead after the download, with predicted lengths | every segment of this scene has the longest length, and its notes say so; asked again at the next scene |
| *End picture…* → *Edit with the image model*, or a storyboard beat's end picture | FLUX.2 [klein] 4B (16 GB) | press *Edit* (or *Make the end picture*) again once it is there | no picture; *Upload* and *Pick a frame* still work |
| *Generate*, or *Fit* → *Outpaint* | FLUX.2 [klein] 4B (with its outpaint LoRA for *Fit*; BiRefNet for *Generate* with cut-out actors) | the picture is made after the download | no picture; *Fit* → *Blurred sides* needs no model |
| A Cast photo or a reference picture is added, or a starting image is cropped | the face detector (0.2 MB) | the pictures get their face boxes, the crop is placed around the faces | draw the boxes by hand; the crop is centred and you place it (asked once per launch) |
| *Train LoRAs* | the training transformer (42 GB), the picture training transformer (7.8 GB) and its trainer script (87 KB), the image model when it is not there, the training environment (about 80 MB), the video model when it is not there or this version of the app pins a new version of it, and, for most *Photo backgrounds*, BiRefNet and the director | the training starts after the download | no training |
| *Train the picture LoRA* | the picture training transformer (7.8 GB) and its trainer script, the image model when it is not there, the training environment, and, for most *Photo backgrounds*, BiRefNet | the training starts after the download | no training |
| A direction or a new scene with the director on, *Retry*, a Cast photo's caption | the director (about 4 GB) | the director starts and what you asked for goes ahead | nothing that needs the director happens; with the director off your words still go as typed |

## Storage and cleanup

- **Scenes** are kept until you delete them: the app never removes a scene's segments, takes, starting picture,
  reference pictures or end pictures by itself, however much they take, nor the pictures you prepare (end pictures not
  sent yet, edits not used yet, storyboard pictures, the new scene's starting picture) until you remove them. It removes only leftovers you never
  had (a stopped render's files, half-written files) and what you deleted (a file a player still shows goes once it is
  let go).
- **When the drive is nearly full**, new segments stop: a direction, a redo, a *Retry*, a new scene and a storyboard's
  video are refused with the drive's free space and what to do, while less than 2.4 GB would be free (the largest
  segment the app can make, plus 1.1 GB kept free for the rest). A segment made while the drive filled up is not kept
  when less than 1.1 GB would be left; the scene stays as it was. Delete scenes to make room, then send it again.
- **Settings** > **Storage** says how much the drive that holds your scenes has free (in red when new segments are
  refused) and shows what your work takes on disk, one tab per kind (*Actors & LoRAs*, *Scenes &
  history*, *Logs*, *Caches & leftovers*), with its clean-ups: *Delete all actors*, *Remove retired LoRA versions*,
  *Delete history*, *Delete logs*, *Clear previews and caches* and *Remove finished trainings' leftovers*. Each one
  lists what goes and the space it frees before you confirm. The LoRA counts include the picture LoRAs, and a picture
  LoRA's training leaves its pictures and its with/without pair among the trainings' leftovers. An actor's current
  LoRAs (outside *Delete all actors*) and anything in use are never removed. Settings, prompt edits and models are configuration, not storage, and are never
  listed there.
- **Delete history** removes every scene with its directions, videos, end pictures, exports and uploaded pictures, and
  makes the database file smaller. It waits while anything renders or waits, and it also deletes any database backup an
  update left. Your settings, the Cast and previews stay.
- **Delete all actors** also removes their trainings' records and their photos' caption drafts.
- **Delete** in *Scenes* or *History* frees the space of those scenes or segments at once.

**Where files live.** Nothing here is committed; `.venv\` and `.local\` are ignored by Git.

| Path | Contents |
|---|---|
| `.venv\` | The Python environment |
| `.local\tools\` | uv, llama.cpp and the downloaded FFmpeg |
| `.local\models\downloaded\` | The models the app fetched (never edit them by hand) |
| `.local\models\overrides\` | Models and LoRAs you add yourself, and the LoRAs the app trained (`video\ltx-2.5\trained\`) |
| `.local\media\` | Scenes: videos, pictures, exports |
| `.local\data\state.sqlite3` | Scene history, the Cast's records and your settings |
| `.local\cast\` | The actors' photos and crops |
| `.local\training\` | LoRA trainings and their results |
| `.local\config\` | Your prompt edits and FFmpeg's location |
| `.local\logs\` | `gpu-worker.log` and `director-llama-server.log` (a new file at each start), `imagegen.log` (the image model) and `training.log` (the trainer), each kept to 4 MiB plus four older files |

## Troubleshooting

For problems with setup or starting, see the README's [Troubleshooting](README.md#troubleshooting).

| You see | Do this |
|---|---|
| The first segment takes longer; its progress says *loading the video model…* | Nothing: the video model loads when the first segment needs it (and after a model switch). The next segments reuse it |
| *The video worker stopped unexpectedly* | It restarts by itself and your direction runs again. If it happens again, run the doctor and check free memory; details are in `.local\logs\gpu-worker.log` |
| *The GPU ran out of memory* | That is the graphics card's memory. Close other programs that use the card and try again. A shorter *Longest segment* or a smaller *Render size* for a new scene (*Settings* > *General*) may help. *Start again* on a failed opening keeps its size: choose the image again for another one |
| *The computer has N GB of memory available; loading the video model needs N GB* | Close other programs and try again. The 4-bit model file (*Settings* > *Models* > *Video*) needs less, and the message names it when it would load now |
| *Windows can give the app N GB more memory (RAM plus page file)* | Close other programs, or let Windows manage the page file size (*Advanced system settings* > *Performance* > *Virtual memory*) |
| A picture is refused because the card is short of memory | Close other programs that use the card, or upload a picture instead |
| Scenes go wrong after you added a LoRA | Switch the LoRA off in *Settings* > *Models* and try again |
