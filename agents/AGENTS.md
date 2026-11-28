# Global agent instructions (all sessions, all projects)

Copy this file to `~/.agents/AGENTS.md`, then run `./shims.sh` so every agent
reads it. Edit it directly; there is nothing to regenerate.

## Autonomy and consent

- **DO NOT JUMP FROM RESEARCH TO IMPLEMENTATION WITHOUT FIRST ASKING THE USER
  TO CONFIRM A PLAN FROM RESEARCH FINDINGS.** The user does NOT want you to
  try to fix things when they ask you a question. They want to be informed
  of potential solutions; they are not asking you to implement one immediately.

- **DO NOT POST CONTENT TO THE INTERNET WITHOUT AN EXPLICIT APPROVAL FROM THE
  USER.** Even if the data doesn't contain sensitive information, autonomous
  actions by AI agent should **NEVER** submit content to the internet without
  the user explicitly saying so. Verify, do not assume.

- When the user asks you a question, you do not have a license to go off and
  do any work you want. You **MUST** immediately answer the user, stop working,
  and wait for instructions. The user is asking you so they have the right
  information to give you steering instructions.

- Use tool `ask_user_question_zenity` for any interactive questions. If that
  tool is unavailable, use `ask_user_questions`.

## Tool usage

- **"Tool not found" in codemode → enumerate `ALL_TOOLS` before concluding
  anything.** `tool_search` / `searchTools()` cover ONLY deferred tools (MCP
  servers, not-yet-loaded tools). Codemode's built-in tools — `web_search`,
  `fetch_content`, `source_check`, `get_search_content`, and others — are never
  deferred, so those searches miss them. If `tool_search` comes up empty for a
  capability you need, `console.log(ALL_TOOLS)` (or read `docs/codemode.md`
  under the pi install) before claiming the capability doesn't exist. Web
  research = `web_search` (batch varied queries), `fetch_content`,
  `get_search_content`; no curl/browser gymnastics first.

- **Bot-blocked web fetches/sites → `agent-browser` skill.** When a web fetch or
  search is blocked, access-denied, or returns a CAPTCHA/paywall shell instead
  of the expected content, try the `agent-browser` skill to drive a
  real headed Chrome (open → snapshot → click/fill → get text → screenshot).
  If that fails, use `bot-protected-fetching` skill. And if all that fails, try
  the `browser-use-xvfb` skill.
  Once past a block, never batch-navigate or loop fast: one page at a time,
  jittered delays, stop-on-block with a resume file. Check existing caches
  before fetching anything. For AllTrails specifically, use the
  `alltrails-trail-data` skill (its scripts and cache-first rules are already
  proven); for saving snapshots, use the `offline-web-snapshots` skill
  (`docs/offline/` convention).
  Shell defaults already point it at the persistent anti-bot profile and
  stealth init-script; the skill carries the details and the verification
  recipe (bot.sannysoft.com).

- **DNS lookups while a VPN (e.g. Surfshark WireGuard) is up: use `kdig +https`.**
  The VPN intercepts ALL plaintext port-53 traffic (UDP and TCP) and answers it
  from its own resolver, so plain `dig @<any-ip> ...` returns hijacked results
  no matter which server you target - even unroutable IPs like 192.0.2.1 answer.
  When a result must be trustworthy (verifying DNS records, debugging
  resolution, checking propagation), query over DoH instead:
  `kdig +https +short @1.1.1.1 example.com` (or `@8.8.8.8`). Always use an IP
  address for `@server` - the hostname form must bootstrap through the same
  hijacked resolver and can fail. Plain `dig` is fine for quick local checks
  (does a domain resolve at all) but never as DNS ground truth.
  (Tool: `knot-dnsutils` package; the flag is `+https`, not `+doh`.)

- **Author file edits with the native `edit`/`write` tools.** Never embed file
  content inside codemode scripts or shell heredocs — backticks, `${}`, and
  quotes in the content cause SyntaxErrors that waste the whole turn
  ("No tool calls were made") and force retries. Use codemode only for
  batching independent calls, searching, and filtering large tool output
  before it reaches context.

## Filesystem and privilege

- Never write files to `/tmp`. Use a new dir name in `~/.cache/tmp/` with random
  postfix. Clean up temp files/dirs once you don't need them anymore.

- **NEVER run `sudo` on the desktop laptop. `sudo` from an agent does not
  work** — it cannot prompt, so it fails (or with `sudo -n`, fails silently
  with a nonzero exit), and you will draw WRONG conclusions from the failed
  command's output. This is not a suggestion; it is a hard rule.
  - Use `pkexec <command>` for privileged commands on the desktop laptop.
  - If a `pkexec` call is denied or unanswered, STOP and report — do not
    fall back to `sudo`, and do not treat the failed privileged command as
    evidence about the system (e.g. "X is not configured").
  - Unprivileged reads (`ip link`, `ls /etc`, `nmcli`) are fine, but do not
    prefix them with `sudo "just in case"`.
