---
name: agent-browser
description: Real Chrome via local `agent-browser` CLI. Use when a web fetch, search, or page request is bot-blocked, access-denied, or returns a CAPTCHA/paywall shell instead of content; when a page needs interaction (login, clicking, form fill) to reach content; or when rendered visuals (screenshot) are wanted.
---

Use `agent-browser` for browser tasks — rendering pages a plain fetch would misread, and any click/login/fill interaction.

## Always run non-headless with bot detection defeated

Default launches are headless and get bot-blocked (`HeadlessChrome` UA, `navigator.webdriver=true`, SwiftShader WebGL). Always launch with these flags:

```bash
agent-browser open "<URL>" --headed --profile ~/.cache/agent-browser-profile \
  --args "--no-sandbox" --init-script ~/.config/agent-browser/stealth.js
```

- `--headed`: visible real window — real user-agent and real GPU.
- `--profile ~/.cache/agent-browser-profile`: persistent profile; cookies/cache survive restarts. Log into sites once in the visible window; later runs are already authenticated.
- `--init-script ~/.config/agent-browser/stealth.js`: deletes `navigator.webdriver` at document-start. Verified to pass all checks at https://bot.sannysoft.com.
- `--args "--no-sandbox"`: required on this machine (AppArmor blocks unprivileged user namespaces).

Equivalent env vars are set in `~/.bashrc` (`AGENT_BROWSER_HEADED`, `AGENT_BROWSER_PROFILE`, `AGENT_BROWSER_INIT_SCRIPTS`, `AGENT_BROWSER_ARGS`); do not strip or override them.

## Basic workflow

1. Open the page with the launch command above.
2. Inspect the rendered page:
   agent-browser snapshot -i
3. Interact using the returned element references:
   agent-browser click @e1
   agent-browser fill @e2 "text"
   agent-browser press Enter
4. Take another snapshot after navigation or page changes.
5. Extract page text:
   agent-browser get text
6. Save a screenshot when visual confirmation is useful:
   agent-browser screenshot ~/.cache/tmp/page.png
7. Close the session when finished:
   agent-browser close

Interactive steps (login, CAPTCHA) are completed by the user in the visible window — never automate credential entry or challenge bypass. Screenshots and downloads go under `~/.cache/tmp/`, not `/tmp`.

To drive an already-running Chrome instead, `agent-browser connect <port|url>` (CDP) or launch with `--auto-connect`.
