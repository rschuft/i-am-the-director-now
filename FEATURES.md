# Features

What I Am the Director Now does for you, and where its limits are. Each feature here is built into the app and
checked by its tests or a real run on the tested PC (Windows 11, an NVIDIA GeForce RTX 5090 with 32 GB, 64 GB of RAM).
Nothing is promised for other graphics cards or PCs: see [What you need](README.md#what-you-need). How to use each
feature is in [USAGE.md](USAGE.md).

## Direct a movie in plain words

- **Type what happens next, and watch it happen.** Each direction becomes a new segment with sound, 2 to 20 seconds
  long, while the scene keeps playing.
- **A director that writes the prompt for you.** A small language model on your CPU looks at the last frame, keeps a
  description of who is in the scene, how they look, the place and the light, and turns your words into a detailed
  prompt for the video model. It is told to bring people in, change a look or the light, or move the camera only when
  your words ask for it. Being small, it can misdescribe what it sees or miss part of a direction. Turn it off to send
  your own prompt exactly as typed.
- **Keep typing ahead.** Up to eight directions wait in a queue and are made in the order you typed them. A failed one
  waits for you to *Retry* or remove it.
- **Segments as long as their action.** The app predicts each segment's length from its words, up to the longest you
  allow. Slow or travelling actions can be cut short.
- **Camera moves from a menu**: push in, pull back, pans, tilts, an orbit, follow and more, added as words you can
  edit. *Handheld* does not make the camera shake: none of 16 measured shots with its words shook.

## One continuous scene

- **No cuts between segments.** Each segment starts from the real last frame of the one before, and the player joins
  them without a gap. A join is continuous but not always invisible: fine detail can change slightly across it.
- **Export the whole scene** as one MP4, joined exactly as the player plays it.
- **Pick up where you left off.** After a restart the scene you were directing plays again and the next direction
  continues it; a direction cut off by a stop or a crash runs again.
- **Go back to another scene.** Continue any scene you made: its history, takes and storyboard come back, and new
  segments continue from its last one.
- **Try again without starting over.** Redo a segment for a new take, and switch between takes. Redoing an earlier
  segment can show a small step where its kept last second begins.

## Start from any picture

- **Fill**: your photo is cut to the scene's shape around the faces, and you can drag to choose another part.
- **Fit**: the whole photo, with the sides blurred or painted in by the image model.
- **Generate**: describe a starting picture and the image model makes it, with the actors you pick.

## Plan with pictures first

- **End pictures.** Choose the picture a segment ends on: edit the last frame with the image model, generate one,
  upload one, or pick a frame from the scene or from a preview. The video is made toward it and ends on it. Your words
  must describe the movement that leads there; with too little movement the picture fades in at the end. The pictures
  you prepare stay with their scene, across a switch to another scene and a restart, until you remove them.
- **Storyboards.** Plan a whole sequence as a row of beats, each with its end picture (seconds per picture on the
  tested PC once the image model is loaded). Change, reorder and retry beats in pictures, then make the video once, in order.

## Your people in your scenes

- **Reference pictures.** Up to five pictures of who is in the scene (four people and one background), named so that
  you can use the names in directions. *Face & hair* takes just a person's face and hair, so their clothes come from
  the scene. References describe the scene for the director; they do not hold a face in the video.
- **A cast you reuse.** Keep actors with their photos; the director drafts a caption for each photo.
- **Train an actor's LoRA on your own PC** from 8 or more captioned photos. An actor's LoRA is used only in the
  segments that actor is in. Faces still drift over a longer scene: a LoRA slows the drift but does not stop it.
  Training needs 28 GB of free video memory.

## Your models, your choice

- **Models download when you need them.** Anything that needs a model that is not there asks first, then downloads it
  and checks every file against its pinned SHA-256. The Hugging Face sign-in and the model licenses are handled in the
  app.
- **Bring your own models and LoRAs.** Files you put in the overrides folder are used beside the app's own, and a
  style LoRA can be switched on for every render ([docs/models.md](docs/models.md)).
- **A 4-bit video model option** that needs less memory, kept 4-bit as it is. Its videos look different and take
  longer to make.

## Private and local

- **Everything is made on your PC.** No cloud service makes your pictures or videos, and the page is served only on
  this PC (`127.0.0.1`), never to another computer.
- **Your scenes stay until you delete them.** The app never removes a scene's videos or pictures to make room: when the
  drive is nearly full, new segments stop and say how much is free. *Settings* > *Storage* shows what your work takes
  and the drive's free space, with clean-ups that say what they free before they run.

## Fits the PC it runs on

- **Checks before it loads.** The app checks the computer's memory and the graphics card's memory before it loads a
  model, and says in plain words what is short and what to do.
- **Less memory, slower instead of failing.** With less RAM the video model runs a leaner way, and the app recommends
  the 4-bit model file where it would help. On a card with less than 25.1 GiB the video and image models take turns.
  These cases were checked on the tested card with the app offered less memory, not on real smaller cards or PCs:
  see [Smaller cards](README.md#smaller-cards) and [Smaller PCs](README.md#smaller-pcs).
