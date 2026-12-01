# Security Policy

## Supported Versions

I Am the Director Now has no packaged releases. Security fixes are made only to the latest code on the `main` branch.

| Version | Supported |
| --- | --- |
| Latest code on `main` | :white_check_mark: |
| Any earlier commit, fork or modified copy | :x: |

Before you report a problem, please check that it still happens on the latest `main`.

## Reporting a Vulnerability

Please report it privately on GitHub, not in a public issue, pull request or discussion:

1. Open the repository's **Security and quality** tab.
2. Choose **Report a vulnerability** and fill in the form. You can also
   [open the form directly](https://github.com/rschuft/i-am-the-director-now/security/advisories/new).

You need to be signed in to GitHub. Please include:

- what someone could do with the problem, and what they would need first (for example, a web page you visit, or a
  file you add to the app);
- the steps to reproduce it, with made-up prompts and pictures;
- the commit you tested (`git rev-parse HEAD`) and your Windows version;
- the graphics card and driver, if they matter.

**Keep private things out of the report.** Don't include your Hugging Face token, pictures of real people, or anything
you made or wrote in the app. Don't attach files from `.local`: the logs and the database can contain your prompts,
and other folders hold your pictures, videos and trained LoRAs. If a log line matters, copy only that line and remove
anything personal.

Please test only on your own copy of the app and your own accounts.

### What to expect

One person maintains this project, so there is no guaranteed response time. Replies and updates are posted on your
private report.

- **If the report is accepted,** the fix is prepared privately and released on `main`. A security advisory then
  explains the problem and how to update. It credits you unless you ask not to be named.
- **If it is declined,** you are told why.

Please don't share the details publicly until a fix is available or we have agreed on a date.

## How the app protects you

- **Only your PC can connect.** The app listens on `127.0.0.1` and doesn't accept connections from other computers.
- **Other websites are refused.** The app checks where each request comes from. A request that changes anything also
  needs a secret that is new each time the app starts.
- **Rendering stays local.** Your prompts, pictures and videos are not sent to an online service to make images or
  video. The app uses the internet to install and update, to download models, and to check your Hugging Face sign-in
  and access to a model.
- **Downloads are checked.** Versions are fixed. When the app downloads a model, or setup downloads a tool such as
  llama.cpp or FFmpeg, the file must match its recorded SHA-256 hash before it is first used.

## What counts as a vulnerability

Examples of problems to report:

- another computer or website can use the app, change something in it, or read what is in it;
- your Hugging Face token, prompts, pictures or videos are exposed or sent somewhere they should not be;
- the app reads, changes or deletes files that it should not touch;
- a picture, model file or download makes the app run code that it should not run;
- a downloaded file is used although it doesn't match its recorded hash;
- a security problem in one of the app's dependencies can be exploited through the app.

These are known limits, not vulnerabilities:

- **Other programs on the same PC can use the app as you,** whichever Windows account they run under. The app is meant
  for a PC used by one person.
- **Your files are not encrypted by the app.** Anyone who can read them through your Windows account, or as an
  administrator, can open what you made. The Hugging Face sign-in is saved outside the app's folder by the Hugging Face
  library.
- **Files you add yourself are not checked against a recorded hash.** This includes your own models and LoRAs, and an
  FFmpeg that was already on your PC. Only use files from sources you trust. A file that makes the app run code it
  should not run is still a vulnerability.
- **Crashes, running out of memory and poor results** are ordinary bugs unless they also cause a security problem.

If a problem is in another project and can't be exploited through this app, please report it to that project.
