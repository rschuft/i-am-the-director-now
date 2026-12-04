# Contributing

Thank you for helping with I Am the Director Now! You can report a bug, share an idea, improve the documentation or
change the code. Most code changes need no graphics card and no AI models.

Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## Where to go

| You want to | Go to |
| --- | --- |
| Ask a question or get help | [Q&A](https://github.com/rschuft/i-am-the-director-now/discussions/categories/q-a) in Discussions |
| Suggest something | [Ideas](https://github.com/rschuft/i-am-the-director-now/discussions/categories/ideas) in Discussions |
| Show something you made with the app | [Show and tell](https://github.com/rschuft/i-am-the-director-now/discussions/categories/show-and-tell) in Discussions |
| Talk about anything else | [General](https://github.com/rschuft/i-am-the-director-now/discussions/categories/general) in Discussions |
| Report a bug, or something wrong in the documentation | [Open an issue](https://github.com/rschuft/i-am-the-director-now/issues/new/choose) |
| Tell us how the app runs on your PC and graphics card | [Hardware report](https://github.com/rschuft/i-am-the-director-now/issues/new?template=hardware_report.yml) |
| Report something that makes the app hard to use with a disability | [Accessibility](ACCESSIBILITY.md#report-a-problem) |
| Report a security problem | The [security policy](SECURITY.md). Never use a public issue. |
| See what is being worked on | The [1.0.0 RC 1 milestone](https://github.com/rschuft/i-am-the-director-now/milestone/1), then the [1.0.0 milestone](https://github.com/rschuft/i-am-the-director-now/milestone/3) |

## What fits this project

Small fixes are welcome without asking first. For anything bigger, please describe the idea in Discussions first, so
that you don't spend time on something we can't accept. These choices shape the project:

- **Everything is made on the user's own PC.** We don't accept online services for making images or video, even for
  comparisons.
- **The app is for one person on one Windows PC with an NVIDIA graphics card.**
- **It stays a small app, not a platform.** It uses its existing tools, such as the official LTX code, llama.cpp and
  FFmpeg, instead of plugin systems or other frameworks.
- **Larger decisions are written down** as [decision records](docs/adr/README.md), with their reasons. If your change
  goes against one, start a discussion. A change to a decision needs the maintainer's agreement and a new or updated
  record.

## How work is tracked

- The planned work is in four milestones: [1.0.0 RC 1](https://github.com/rschuft/i-am-the-director-now/milestone/1), a
  release candidate (v1.0.0-rc.1, a GitHub prerelease) that the project owner starts using the app on;
  [1.0.0](https://github.com/rschuft/i-am-the-director-now/milestone/3), the first release, whose release hardening keeps
  installs working through updates from the release candidate on;
  [Accessibility](https://github.com/rschuft/i-am-the-director-now/milestone/2); and
  [Performance](https://github.com/rschuft/i-am-the-director-now/milestone/4), the work after 1.0.0 on the quality of
  the director's and the video model's results and on speed and resources
  ([decision record](docs/adr/0037-performance-work-is-planned-after-1-0-0.md)).
- Each piece of work is an issue, and the slices it is done in are its sub-issues. Its progress shows in the count of
  its closed sub-issues.
- The label "in progress" is only on the sub-issue (or an issue without sub-issues) that someone is working on now.
- An issue that is "blocked by" an open issue is not ready yet. An issue with no open blocker and no "in progress"
  label is free to pick up: say so in the issue first, so that two people don't do the same work. For an issue with
  sub-issues, pick one of its sub-issues, never the issue itself.
- A quality gap that was measured, but that the first attempts didn't move, is closed as "not planned for now" with
  the label `known limit`, with its figures in the issue and the docs, and it's looked at again after 1.0.0, in the
  Performance milestone's [review of the known limits](https://github.com/rschuft/i-am-the-director-now/issues/131).
- Security problems never go in an issue: follow the [security policy](SECURITY.md).

## Set up

You need Windows and PowerShell 7, Git, 64-bit Python 3.12 (with the `py` launcher) and Node.js 24. The browser tests
also need Microsoft Edge. You need an NVIDIA card only to run the AI models. The README's
[What you need](README.md#what-you-need) section has the details.

1. Fork the repository and clone your fork into a short folder path, such as `C:\src`.
2. In the cloned folder, install everything you need for development. This downloads several gigabytes the first time,
   but no AI models:

   ```powershell
   pwsh -NoProfile -File scripts\bootstrap.ps1 -Dev
   ```

3. Create a branch for your change.

Once the test tools are installed, setup keeps them, also when you run it without `-Dev`. If something goes
wrong, run `scripts\doctor.ps1`. It checks your setup and suggests fixes, but doesn't install or repair
anything.

Don't install packages into `.venv` by hand or change dependency versions on your own. Versions and file hashes are
fixed so that everyone gets the same setup. If your change needs a new dependency or another version, ask in
Discussions first.

## Find your way around

| Place | What is there |
| --- | --- |
| `src/i_am_the_director_now/` | The Python app: the server, the scene logic, the director, rendering, pictures, training and saved data |
| `web/src/` | The page (React and TypeScript) |
| `tests/unit/`, `tests/contract/` | Tests that need no graphics card, including the browser tests |
| `tests/windows_gpu/` | Tests that use the real graphics card and models |
| [ARCHITECTURE.md](ARCHITECTURE.md) | How the parts work together, and the rules that the code enforces |
| [docs/adr/](docs/adr/README.md) | Why things are the way they are |
| [docs/http-api.md](docs/http-api.md), [docs/models.md](docs/models.md) | The server's API, and how models and LoRAs work |

Read the parts of ARCHITECTURE.md about the area you are changing before you start. Coding agents follow
[AGENTS.md](AGENTS.md) and [CLAUDE.md](CLAUDE.md), which also list problems to avoid in each area.

## Make your change

- **Do one thing.** Separate changes are easier to review in separate pull requests.
- **Test what the change does,** not how the code is written. For a bug, add a test that fails without your fix and
  passes with it. Don't make tests wait for a fixed time or check the exact wording of documentation.
- **Update the documentation in the same pull request,** and say only what is true now. The commit history already
  shows what changed.
- **Use plain words in the app.** Say what happened and what the person can do next. Don't show code names or raw
  errors.
- **Check changes to the page yourself.** Do the whole task in windows 1280 and 390 pixels wide, look at the result,
  and follow the [accessibility steps](ACCESSIBILITY.md#contributing).
- **Protect people's privacy.** Never commit anything from `.local`, a Hugging Face token, someone's prompts, pictures
  or videos, or the names of their own model files. Test pictures show fictional people, never real ones. Say how you
  made a new one in [PROVENANCE.md](tests/fixtures/images/PROVENANCE.md), with no online service.
- **Respect licences.** Don't copy code from GPL projects; you may learn from their ideas. If you add something made by
  someone else, check its licence, keep its copyright notice and list it in [THIRD_PARTY.md](THIRD_PARTY.md). Your
  contribution is released under this project's [MIT licence](LICENSE).

You may use AI tools, but you are responsible for the result. Read and test everything before you send it. Never give
an online AI tool anyone's private prompts, pictures, videos or files from the app.

## Run the tests

In the cloned folder:

```powershell
# the Python and browser tests
.venv\Scripts\python.exe -I -m pytest -q

# the tests of the page's rules
npm --prefix web test
```

The full Python run takes 10 minutes or more. While you work, run only the tests for what you are changing, for
example `.venv\Scripts\python.exe -I -m pytest -q tests\unit\test_storyboard.py`.

After you change the page, run `scripts\bootstrap.ps1 -Dev` again before the browser tests. It checks the page's code
and builds the page again, so that the tests use your change.

**The GPU and live director tests don't run by default.** They load the real models, and some can use a lot of memory
or affect a running app. Run them only when your change needs them and after you have read "GPU runs" and "A running
app and real state" in [CLAUDE.md](CLAUDE.md). You don't need this hardware to contribute: say in your pull request
that you couldn't run them.

## Open a pull request

Push your branch to your fork, open a pull request to `main` and complete the template. The pull request and its
commits should say what changed and why.

- **Title and commits use [Conventional Commits](https://www.conventionalcommits.org/):** `feat(area): ...` for
  something new people can see or use, `fix(area): ...` for a fix, and `docs:`, `test:`, `refactor:` or `chore:` for
  the rest. Add `!` after the type for a change that breaks an existing install. For example:
  `fix(cast): keep the chosen face after a photo is removed`.
- **Link the issue:** write "Closes #n" when the pull request finishes it, and "Part of #n" otherwise.
- **Don't change the version.** release-please sets it from the merged commits, and keeps a release pull request open
  with the CHANGELOG.

Code scanning (CodeQL) runs on every pull request, and its findings are fixed before a merge. The tests don't run
automatically, so please say which tests you ran, and what you couldn't test.

One person maintains this project, so a review can take a while. You may be asked for changes. Sometimes a good change
still isn't right for this project; you will be told why.
