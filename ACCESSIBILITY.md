# Accessibility

I Am the Director Now turns your ideas into video, and we want people with disabilities, including people who use
assistive technology, to be able to use it and contribute to it. This page covers our goals, what we know works, what
doesn't work yet, and how to tell us about a problem.

**The app has not had a full accessibility review.** It has not been tested with a screen reader or any other
assistive technology, or by people who rely on one. If something stops you, please [tell us](#report-a-problem).

## Goals

We work toward [WCAG 2.2 Level AA](https://www.w3.org/TR/WCAG22/). It guides our work; it is not a claim that the app
meets it. These matter most:

- **Keyboard:** you can reach and use every control without a mouse, see where you are, and never get stuck.
- **Screen readers:** controls have clear names, headings are in order, and progress and errors are announced.
- **Reading:** words are plain, text stands out from its background, and colour is never the only way to tell
  something.
- **Zoom:** you can use the app at 200% zoom and in a narrow window.
- **Movement:** the app follows your system's setting for less movement.

## Supported environments

The app runs on a Windows PC, and its page opens in a browser on that PC. The page is in English.

| | What we know |
| --- | --- |
| Microsoft Edge | Used for the project's automated browser tests, with windows 1280 and 390 pixels wide |
| Other browsers | Not tested. They need Media Source Extensions and must be able to play H.264 video and AAC sound. |
| Keyboard | Automated tests cover some tasks, such as choosing a person from a list, moving between some tabs, and deleting and closing a window. There has been no full keyboard check. |
| Zoom, Windows contrast themes and voice control | Not tested |
| NVDA, JAWS, Narrator and other assistive technology | Not tested |

Phones and tablets can't open the page, because the app accepts connections only from its own PC.

## Known limitations

We found these by reading the page's code. They are not a complete list, because the page has not had a full review.
Each limitation, and the full review still to come, is tracked as an issue in the
[Accessibility milestone](https://github.com/rschuft/i-am-the-director-now/milestone/2).

- **Videos have no captions or spoken descriptions.** This includes the video and sound the app makes, and the scenes
  you export. History keeps the words you wrote for each segment, but they may not describe everything that can be
  seen or heard. You can add captions to an exported scene with another program.
- **Picture descriptions say what a picture is for, not what it shows.** For example, a screen reader hears "The end
  picture". Some small pictures have no description.
- **Drawing, moving or resizing the box around a person needs a mouse, pen or touch.** With a keyboard, you can choose
  only a face that the app found. If it didn't find the right face, try another picture.
- **Keyboard focus can be hard to see.** The box where you describe an end picture has no visible focus outline. Some
  other boxes show focus only by changing the colour of a thin border.
- **The edges of text boxes are faint,** so it can be hard to see where they are. The main text colours have strong
  contrast with the page background, but we haven't checked every colour or state.
- **Keyboard focus can leave an open window,** such as Settings or Cast, and move to the page behind it.
- **The Tab key skips the Scenes and History sections.**
- **The page has no main heading, and some headings skip a level.** This can make it harder to move around with a
  screen reader.
- **The app doesn't always follow the setting for less movement.** Its busy indicators keep moving, and some preview
  videos in Cast play on their own, without sound.
- **Some explanations appear only when you point at something with a mouse.**

## Contributing

When a change affects what people see or use, please:

- **Use only the keyboard** to do the whole task. Check that the order makes sense, that focus is always easy to see,
  that nothing traps you, and that focus moves somewhere sensible when something opens, closes or disappears.
- **Check names and states.** Every control needs a name that says what it does. Use normal HTML controls where you
  can. Make sure that switches, tabs and menus tell assistive technology what state they are in, and that progress and
  errors are announced.
- **Check how it looks** in windows 1280 and 390 pixels wide and at 200% zoom. Check contrast, and don't use colour as
  the only way to tell something. Don't put anything people need only in text that appears when they point at
  something. Follow the setting for less movement.
- **Describe pictures** when they add information. Leave the description empty when a picture is only decoration.
- **Write clear documents.** Use headings in order, real lists, link text that says where the link goes, and headers
  for table columns. Put a text version beside each diagram.

If you can, also use a screen reader and an automated accessibility checker. The project has no automatic
accessibility check, so say in your pull request what you checked, how you checked it and what you couldn't check.

## Report a problem

We treat a report about accessibility as helpful experience, not a complaint. You can:

- [open an accessibility issue](https://github.com/rschuft/i-am-the-director-now/issues/new?template=accessibility.yml),
  which needs a GitHub account and which anyone can read; or
- email [ryan.schuft@gmail.com](mailto:ryan.schuft@gmail.com) if you want to report it privately or don't use GitHub.

Please include what you can:

- what you were trying to do, and what got in the way;
- the part of the app you were using (there is no need to send a link);
- the steps that lead to the problem;
- your Windows version, your browser, and any assistive technology you use, with their versions;
- the app version (run `git rev-parse HEAD` in its folder).

You don't need to tell us about a disability, a diagnosis or anything else personal. Screenshots and recordings are
optional. Use made-up words and pictures, and don't include anything private. Please report security problems as
described in the [security policy](SECURITY.md).

### How serious it is

You don't need to choose a level. We choose one when we look at the report, and work on the most serious problems
first:

- **Critical:** it stops you doing something essential, such as starting a scene or sending a direction.
- **Serious:** it makes something essential very hard, but there is another way to do it.
- **Moderate:** it makes something slower or more confusing.
- **Minor:** it has little effect on using the app.

### What to expect

One person maintains this project, so we can't promise when we will reply or fix a problem. We will:

- treat you and your report with respect, and not ask about your health;
- explain what we can do next, and tell you when that changes;
- suggest another way to do the task when we know one;
- explain if something outside this project causes the problem or limits what we can do;
- ask you to check the fix, if you want to.

## Who looks after accessibility

The project's maintainer, [@rschuft](https://github.com/rschuft), looks after accessibility reports and this page. The
page is updated when the app's accessibility changes or we learn more about it.

Do you have an idea for improving this page or the way we work? Please open an issue or a pull request. To report
something that gets in your way, use [Report a problem](#report-a-problem).
