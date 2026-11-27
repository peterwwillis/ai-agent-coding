# Issue tracker

Where work items live for this repository, and the exact commands to use them.
The `to-tickets`, `triage`, `to-spec` and `implement` skills read this file.

## Where

<GitHub Issues on `<owner>/<repo>` / local markdown under `.scratch/<feature>/`
/ Jira project `<KEY>` / other>

## Commands

<Replace with the real ones; delete what does not apply.>

```sh
# list open work
gh issue list --state open

# file an issue
gh issue create --title "<title>" --body "<what, why, acceptance>"

# local markdown alternative
ls .scratch/*/            # one directory per feature
```

## Conventions

- Title: imperative, one line.
- Body: what is wrong or wanted, why it matters, and how we will know it is
  done (the acceptance line the agent will be held to).
- Labels: <list the ones actually used>.
- Link related issues and PRs in the body.
- Close with a reason that names the commit or PR.

## Pull requests in the queue?

<No — PRs are for humans / Yes — external PRs are triaged like issues.>
