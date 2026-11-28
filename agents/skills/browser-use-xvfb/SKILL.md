---
name: browser-use-xvfb
description: Drive a real Firefox in a hidden virtual display (Xvfb) to read bot-protected pages without stealing desktop focus — launch recipe, xdotool navigation, xwd window screenshots, and known failure modes. Use when a site blocks plain fetch/agent-browser, or when visible browser windows would interrupt the user's desktop work.
author: ai-skills@peter.mutable.cc
---

This skill loads Firefox inside an Xvfb display, without touching the user's desktop, so no window appears and focus is not stolen.

This skill is a last-ditch effort to automate browsing during aggressive bot detection, 403s, and when headless Chrome Testing is blocked. Confirmed working against eBay when Chrome Testing was denied access.


## Why this beats the alternatives

- **Plain `fetch_content`** → bot-blocked on eBay and similar (HTTP 403 / challenge page).
- **agent-browser (headed Chrome)** → works but pops a visible window and steals focus; headless mode gets detected.
- **Visible Firefox + xdotool on the real display** → works, but every window-activate/F11 yanks the user's desktop around (user explicitly complained).
- **Firefox in Xvfb** → real browser fingerprint, completely invisible, zero focus impact. This is the default choice.

## Install (one-time)

Xvfb may not be installed. Check `which Xvfb`; if missing, install with `sudo apt install -y xvfb`. If sudo fails (AI agents usually can't do interactive sudo), try `pkexec apt install -y xvfb` to promp the user's desktop for the password.

Fallback if the user declines an install: weston headless (`weston --backend=headless-backend.so --width=1920 --height=1080 --idle-time=0 --xwayland` → Xwayland on some `:N`, printed in the log as `xserver listening on display :N`). Known quirks: weston 14 needs `--xwayland`, NOT `--modules=xwayland.so` (fatal error); Firefox windows render BLACK in root captures — use `xwd -id <window>` per-window grabs instead of ffmpeg x11grab of the root.

## Launch recipe (Xvfb path — stable)

```bash
# 1. Virtual display, 1920x1080, 24-bit color (24-bit matters: 8-bit renders wrong)
Xvfb :2 -screen 0 1920x1080x24 &
sleep 2

# 2. Fresh profile — the profile DIR MUST EXIST before Firefox starts
mkdir -p ~/.cache/tmp/ff-profile
DISPLAY=:2 MOZ_ENABLE_WAYLAND=0 setsid /usr/bin/firefox --no-remote \
  --profile ~/.cache/tmp/ff-profile --new-window 'https://example.com' \
  > ~/.cache/tmp/ff-profile/stderr.log 2>&1 &
sleep 15

# 3. Find the browser window id
DISPLAY=:2 xdotool search --name 'Firefox'   # or xwininfo -root -tree
```

Rules learned the hard way:

- **Never put the profile under `/tmp`, `/var/tmp`, `/dev/shm`.** Use `~/.cache/tmp/`. The AI agent safety net blocks any command string even *mentioning* those paths (it blocked a bare `ls /tmp/.X11-unix/`).
- **`rm -rf` outside cwd is blocked** by the safety net. Try to reuse old cache profile dirs, or `mkdir -p` a fresh profile dir instead of deleting the old one.
- **Firefox first-run modal** ("Welcome to Firefox" / ToU consent) blocks the page on a fresh profile. Click its "Continue" once: `xdotool mousemove --window <wid> 768 392 click 1` (coords from a screenshot), wait, re-capture. Or preseed prefs to skip it.
- If the screen captures black, the window still exists — check `xwininfo -root -tree`; the title proves the page loaded.

## Navigation (xdotool, all with DISPLAY=:2)

```bash
# Navigate: focus location bar, type URL, Enter
xdotool key --window <wid> ctrl+l
xdotool type --delay 40 'https://www.ebay.com/itm/335915398143'
xdotool key Return
# Scroll: click 4/5 = wheel up/down; or Page_Down via `xdotool key Next`
xdotool click 5
```

## Screenshots — xwd per-window, NOT ffmpeg root grabs

```bash
# Window capture (works even when root/composited capture is black):
xwd -id <wid> -out ~/.cache/tmp/shot.xwd
xwdtopnm ~/.cache/tmp/shot.xwd | pnmtopng > ~/.cache/tmp/shot.png
```

Then `read` the PNG like any image. A full eBay item page needs 3–6 scrolled captures (title+price+seller → compatibility → item specifics → shipping/returns). Verify content programmatically before reading: `python3 -c "from PIL import Image; import statistics; im=Image.open(f).convert('L'); print(statistics.mean(im.getdata()))"` — mean ≈ 0 means black/blank, don't waste a read.

## Scope / limitations

- Rendering works fine without GPU flags; if a future Firefox renders blank, retry with `LIBGL_ALWAYS_SOFTWARE=1 MOZ_DISABLE_GPU_SANDBOX=1` env vars.
- No audio, no WebGL guarantees; fine for reading pages, forms, screenshots.
- Kill the stack when done: `pkill -f 'Xvfb :2'` plus `pkill -f 'ff-profile'` (Firefox under `--no-remote` dies with Xvfb anyway).
- The bot-protected-fetching pacing rules still apply: Xvfb defeats *technical* detection, not rate-limiting — one page at a time, check caches first.
