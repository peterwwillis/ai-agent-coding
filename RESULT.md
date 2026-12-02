# RESULT — devbox: Ubuntu's libwebsockets (ttyd segfault fix) + browser shell starts in /workspace

Task: `fix(devbox): pin Ubuntu libwebsockets, start ttyd in /workspace`
Branch: `feature/ttyd-lws-pin`
Based on `main` @ `9b2198d`.

Two production defects in `svcs/devbox`, both diagnosed on the live VPS container
by the dispatcher; this change is the repo side of the fix.

## Diff

```
 svcs/devbox/Dockerfile.devbox                      | 25 +++++++++++++++++++++-
 svcs/devbox/apt/preferences.d/50-libwebsockets-ubuntu.pref | 24 +++++++++++++++++++++
 svcs/devbox/custom-services.d/ttyd                 |  8 +++++++
 3 files changed, 56 insertions(+), 1 deletion(-)
```

### 1. Bug 1 — apt ttyd segfaults on client disconnect

Mechanism: an **apt preference**, copied into the image, plus an explicit
install of the two pinned packages in the same layer that installs `ttyd`.

`svcs/devbox/apt/preferences.d/50-libwebsockets-ubuntu.pref` (new):

```
Package: libwebsockets19t64 libwebsockets-evlib-uv
Pin: version 4.3.5-3ubuntu1*
Pin-Priority: 1001
```

`Pin-Priority: 1001` is the point: it is above every repository (archive/security
max 990, a PPA 500) *and* above 1000, which is the threshold that allows apt to
install the pinned version as a **downgrade**. One file therefore covers the
image build, a future base image that ships the PPA build, and an `apt-get
upgrade` inside a running container.

`Dockerfile.devbox`:

- `COPY svcs/devbox/apt/preferences.d/50-libwebsockets-ubuntu.pref
  /etc/apt/preferences.d/50-libwebsockets-ubuntu.pref` — before the install RUN,
  so the first `apt-get update` in that RUN already resolves against the pin. The
  file stays in the final image (it is under `/etc`, not the `/config` volume).
- In that RUN: `apt-get install -y --no-install-recommends --allow-downgrades`,
  and `libwebsockets-evlib-uv` + `libwebsockets19t64` added to the package list.
  `--allow-downgrades` is what makes the pin usable if the package is already
  installed; the explicit names are what make apt act on an installed package
  rather than just "keep what is there". `ttyd` itself is untouched
  (1.7.7-4build1, still the distro package — no vendored binary anywhere).

### 2. Bug 2 — browser shell started in the s6 service directory

`custom-services.d/ttyd` now does

```sh
cd /workspace 2>/dev/null || cd /config
exec s6-setuidgid abc ttyd -p 7681 -W bash -l
```

so `bash -l` inherits `/workspace` (the `working_dir` the compose file already
sets) instead of `/run/s6-rc:s6-rc-init:<id>/servicedirs/custom-svc-ttyd`.
`/workspace` only exists because the compose bind mounts create it; if it is
missing (a bare `docker run`, or the `shell` target) the fallback is `/config`,
which is always present (VOLUME, `abc`'s home) — `set -e` would otherwise kill
the service on a plain `cd`.

## `rdepends` check (the downgrade must not touch the desktop)

From the built `devbox:latest` (base + toolchain, i.e. the state that has the PPA
build installed):

```
$ apt-cache rdepends --installed libwebsockets19t64
libwebsockets19t64
Reverse Depends:
  libwebsockets-evlib-uv
$ apt-cache rdepends --installed libwebsockets-evlib-uv
libwebsockets-evlib-uv
Reverse Depends:
  ttyd
```

Cross-checked against `/var/lib/dpkg/status`:

```
libwebsockets-evlib-uv: Depends: libwebsockets19t64 (= 4.3.5-3xtradeb1.2604.1), libc6 (>= 2.4), libuv1t64 (>= 1.4.2)
ttyd: Depends: libwebsockets-evlib-uv, libc6 (>= 2.38), libcap2 (>= 1:2.10), libjson-c5 (>= 0.15), libssl3t64 (>= 3.0.0), libuv1t64 (>= 1.4.2), zlib1g (>= 1:1.2.6)
```

The dependency chain is exactly `ttyd -> libwebsockets-evlib-uv ->
libwebsockets19t64` and nothing else. Nothing in the desktop stack (Selkies,
labwc, LXQt) links libwebsockets, so the pin cannot break X. Note the evlib-uv
`Depends:` is an **exact-version** dependency, which is why both packages are
pinned together.

Also worth recording: `lscr.io/linuxserver/webtop:ubuntu-lxqt` does **not** ship
libwebsockets at all — the PPA build arrives during *our* build, because the
base's xtradeb source outranks Ubuntu's. So on today's base the pin prevents the
bad build from ever being selected; it does not have to repair an existing
install. `--allow-downgrades` is defensive for a base image that already carries
it.

## Verification actually run

Everything below was run on the laptop (Colima, Docker 29.2.0). **The full
multi-GB image was NOT built** — see "What was not run".

### A. Reproduce the bug, on the same base, without the pin

Container from the existing `devbox:latest` (base + toolchain, PPA build
installed), ttyd started as `abc` on a spare port:

```
$ s6-setuidgid abc ttyd -p 9000 -W bash -l &
BASELINE before curl: LISTENING
token fetched ok
BASELINE after GET /token close: DEAD
[... ttyd log tail]
N:  Listening on port: 9000
N: __lws_lc_tag:  ++ [wsisrv|0|adopted] (1)
N: HTTP /token - 127.0.0.1
```

One plain `GET /token` and the process is gone — the production symptom,
reproduced on this machine, not just on the VPS.

### B. Pin resolves the candidate to Ubuntu's build (`--dry-run`)

Same container, pref file written to `/etc/apt/preferences.d/`,
`apt-get update`:

```
$ apt-cache policy libwebsockets19t64
  Installed: 4.3.5-3xtradeb1.2604.1
  Candidate: 4.3.5-3ubuntu1.1
     4.3.5-3xtradeb1.2604.1 500 (ppa.launchpadcontent.net/xtradeb/apps)
     4.3.5-3ubuntu1.1 1001 (archive.ubuntu.com resolute-updates, security)
     4.3.5-3ubuntu1 1001 (archive.ubuntu.com resolute)

$ apt-get install -y --no-install-recommends --allow-downgrades --dry-run \
    libwebsockets19t64 libwebsockets-evlib-uv
The following packages will be DOWNGRADED:
  libwebsockets-evlib-uv libwebsockets19t64
0 upgraded, 0 newly installed, 2 downgraded, 0 to remove and 84 not upgraded.
```

### C. Real install + the crash test on the same image

```
$ apt-get install -y --no-install-recommends --allow-downgrades \
    libwebsockets19t64 libwebsockets-evlib-uv
dpkg: warning: downgrading libwebsockets19t64:amd64 (4.3.5-3xtradeb1.2604.1) to (4.3.5-3ubuntu1.1)
...
$ dpkg -l | grep libwebsockets
ii  libwebsockets-evlib-uv:amd64  4.3.5-3ubuntu1.1  amd64  lightweight C websockets library
ii  libwebsockets19t64:amd64      4.3.5-3ubuntu1.1  amd64  lightweight C websockets library
```

ttyd then run on a spare port and hit with `GET /token` **and** a real WebSocket
(`/tmp/ws_test.py`: `GET /token`, raw upgrade with `Sec-WebSocket-Protocol: tty`,
hold 6 s, close, re-check the listener):

```
listener before: up
token fetched: 13 bytes
listener after GET /token close: up
ws handshake: HTTP/1.1 101 Switching Protocols
ws closed
listener after ws close: up
=== still alive? ===
ttyd process alive
```

### D. The change as a build: probe image of just the changed layer

A throwaway Dockerfile (`FROM lscr.io/linuxserver/webtop:ubuntu-lxqt` + the new
`COPY` + the changed `apt-get install` line, nothing else) built from the repo
root with the real build context, so the `COPY` path and the package resolution
were exercised for real:

```
$ docker build -f probe.Dockerfile -t devbox-pin-probe .
sha256:f251c2dbf883f4379064db01bcf050ad96bdf4a4c4da59b43a6dd83b4d913570
```

Verification steps 1–3 from the task, inside a container of that image:

```
=== 1. dpkg -l | grep libwebsockets ===
ii  libwebsockets-evlib-uv:amd64  4.3.5-3ubuntu1.1  amd64
ii  libwebsockets19t64:amd64      4.3.5-3ubuntu1.1  amd64
=== ttyd ===
ii  ttyd  1.7.7-4build1  amd64  Share your terminal over the web
=== 2/3. crash test (GET /token close, then a 6s WebSocket) ===
listener before: up
token fetched: 13 bytes
listener after GET /token close: up
ws handshake: HTTP/1.1 101 Switching Protocols
ws closed
listener after ws close: up
```

Clean ttyd log on that run — the close path completes instead of taking a
signal:

```
N:  Listening on port: 9001
N: __lws_lc_tag:  ++ [wsisrv|0|adopted] (1)
N: HTTP /token - 127.0.0.1
N: __lws_lc_untag:  -- [wsisrv|0|adopted] (0) 367μs
N: WS   /ws - 127.0.0.1, clients: 1
N: WS closed from 127.0.0.1, clients: 0
N: __lws_lc_untag:  -- [wsisrv|1|adopted] (0) 6.000s
```

### E. Bug 2 — the `cd` behaves in both cases

The real `custom-services.d/ttyd` from this branch, run in the probe container
with a stand-in `ttyd` on `PATH` that prints its cwd and user:

```
=== case A: /workspace does NOT exist (compose mounts missing) ===
/workspace absent
fake ttyd: cwd=/config user=abc args=-p 7681 -W bash -l
=== case B: /workspace exists (compose bind mounts -> working_dir) ===
fake ttyd: cwd=/workspace user=abc args=-p 7681 -W bash -l
```

`sh -n svcs/devbox/custom-services.d/ttyd` is clean (the script is `#!/bin/sh`).

## What was NOT run

- **No full image build.** `docker compose build` for `devbox:webtop` pulls in the
  whole mise toolchain (multi-GB); that is the VPS's job. What was built instead
  is the probe image in D: the base plus exactly the changed `COPY` and install
  commands. Its apt behaviour is the same as the real build's first RUN, but the
  mise/Dockerfile parts after it were not executed here.
- **Verification step 4 (s6 `up` / no restarts over time) was not run** — it needs
  a container of the full image under s6-overlay. The evidence for it is
  indirect but strong: the process stays alive through the exact disconnect that
  previously killed it (A vs C/D), so s6 has nothing to restart.
- **No `.deb` fallback was needed**, so none was built: the pin works at build
  time and `ttyd` stays the distro package.

## Deliberately not changed

- `ttyd` version (1.7.7-4build1) — the distro package is fine against a working
  libwebsockets, so no version bump and no vendored/static binary.
- Ports, volumes, networks, `working_dir`, `PUID`/`PGID`, the `sshd` service,
  other services in `svcs/`.
- The xtradeb PPA and its source file: other packages in the base may want it,
  and the pin is scoped to two package names, so removing or disabling the PPA
  would be a wider change with no benefit here.
- No dingles issue was opened for this task (it arrived as a dispatched work
  item, and the store in this worktree reports an incomplete issue working copy —
  `dingles status`). The commit body names the defects instead of a `Refs:`
  line. Add one on merge if the tracker needs it.

## Residual risk

The pin is version-string based: `4.3.5-3ubuntu1*`. If Ubuntu rebases
libwebsockets to a new upstream version, the pin stops matching and the PPA build
can win again (or a newer PPA upstream version would). The verification step that
catches it is the `dpkg -l | grep libwebsockets` check — it is recorded in the
preference file's comment so it is found when someone next rebuilds.