## Learnings (hard-won; read before debugging)

Every entry here cost someone time. Add one when a bug takes more than a few
minutes to understand, when a tool behaves in a way the docs do not say, or
when a fix looks obvious in hindsight.

Format: **symptom → cause → fix**, with the exact error text when it matters.

- <`HTTP 428 Precondition Required` on the browser E2E socket = client and
  server Playwright versions differ, not a network problem. Pin both.>
- <`address already in use` on a unix socket after a crash = stale socket file.
  Probe it and remove only if no live peer answers.>
- <Starting the dev server twice leaves the port held by an orphaned child;
  kill by port (`fuser -k 8080/tcp`), not by the wrapper's PID.>

Keep this list short and specific. If an entry grows into a procedure, move it
to a skill; if it is only true in one directory, move it next to that code.
