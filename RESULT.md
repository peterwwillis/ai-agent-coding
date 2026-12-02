# RESULT — devbox: browser/ssh services get the container environment

Task: `fix(devbox): run ttyd and sshd through with-contenv`
Branch: `feature/devbox-shell-env`, based on `main` @ `0cc15fd`.

The browser terminal on the VPS gave a shell with almost no environment
(`HOME`, `USER`, `LOGNAME`, `SHELL`, `LANG` all missing), so `cd ~` landed in
`/` and git/mise/pip/ssh lost their config and cache directories.

Cause: s6-overlay keeps the container environment in
`/run/s6/container_environment/`, and a longrun only receives it when its run
script is started through `with-contenv`. Both custom services started with a
plain `#!/bin/sh`, so they inherited only the supervision tree's minimal env.

Fix: one shebang change per service, plus `USER`/`LOGNAME`, which are empty
even in the container env. `HOME` is not hard-coded — it comes from the
container env, so PUID/PGID and the `/config` volume stay the source of truth.

## Diff

```
 svcs/devbox/custom-services.d/sshd | 10 +++++++++-
 svcs/devbox/custom-services.d/ttyd | 16 +++++++++++++++-
 2 files changed, 24 insertions(+), 2 deletions(-)
```

```diff
--- i/svcs/devbox/custom-services.d/ttyd
+++ w/svcs/devbox/custom-services.d/ttyd
@@ -1,4 +1,4 @@
-#!/bin/sh
+#!/usr/bin/with-contenv sh
 ...
 set -eu
 
+# USER and LOGNAME are empty even inside the container env; the shell `bash -l`
+# below is a dev shell and tools read them.
+export USER=abc LOGNAME=abc
+
 cd /workspace 2>/dev/null || cd /config
 
 exec s6-setuidgid abc ttyd -p 7681 -W bash -l
```

```diff
--- i/svcs/devbox/custom-services.d/sshd
+++ w/svcs/devbox/custom-services.d/sshd
@@ -1,4 +1,4 @@
-#!/bin/sh
+#!/usr/bin/with-contenv sh
 ...
 set -eu
 
+# Empty even inside the container env; s6-setuidgid does not set them either.
+export USER=abc LOGNAME=abc
+
 if [ "${START_SSHD:-}" != "1" ]; then
```

The `cd /workspace 2>/dev/null || cd /config` line, the `exec s6-setuidgid abc
ttyd -p 7681 -W bash -l` line, and everything in `sshd` after the gate are
unchanged. No other file is touched: no Dockerfile, ports, volumes or networks.

## Verification

Full image not built (multi-GB). Probe image: `lscr.io/linuxserver/webtop:ubuntu-lxqt`
plus the two `COPY` lines and the same `chmod 0755` / `chown root:root` step.

### 1. Syntax

```
$ sh -n svcs/devbox/custom-services.d/ttyd && echo 'ttyd: syntax OK'
ttyd: syntax OK
$ sh -n svcs/devbox/custom-services.d/sshd && echo 'sshd: syntax OK'
sshd: syntax OK
```

(The shebang names `sh` explicitly, so the interpreter is still `/bin/sh`; no
bashisms were added.)

### 2. The container environment is present and populated

```
$ docker exec withcontenv-probe printenv HOME SHELL LANG
/config
/bin/bash
en_US.UTF-8
$ docker exec withcontenv-probe printenv USER LOGNAME
(empty, exit 1)
$ docker exec withcontenv-probe ls /run/s6/container_environment/
BWRAP CUPS_SERVER ... HOME HOSTNAME LANG LANGUAGE ... PATH PUID PGID SHELL ... TZ ...
```

### 3. Production path reproduced with a stand-in `ttyd`

Stand-in `/usr/local/bin/ttyd` (the base image has no real ttyd, so this is the
only one on `PATH`) prints `env | sort`, `pwd` and `id`. The service script is
run with a minimal, s6-like environment (`env -i PATH=<default path>`), so
nothing from my `docker exec` shell leaks in.

Before (HEAD version, `#!/bin/sh`):

```
$ docker exec withcontenv-probe env -i PATH=$MINPATH /usr/local/bin/before-ttyd
=== fake ttyd: pwd ===
/workspace
=== fake ttyd: id ===
uid=1000(abc) gid=1000(abc) groups=1000(abc),27(sudo),100(users),990(docker)
=== fake ttyd: env | sort ===
OLDPWD=/
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
PWD=/workspace
```

That is the reported bug: no `HOME`, no `SHELL`, no `LANG`, no `USER`.

After (this change):

```
$ ls -l /custom-services.d/ttyd
-rwxr-xr-x 1 root root 2037 /custom-services.d/ttyd      # #!/usr/bin/with-contenv sh
$ docker exec withcontenv-probe env -i PATH=$MINPATH /custom-services.d/ttyd
=== fake ttyd: pwd ===
/workspace
=== fake ttyd: id ===
uid=1000(abc) gid=1000(abc) groups=1000(abc),27(sudo),100(users),990(docker)
=== fake ttyd: env | sort ===
BWRAP=/config/.local/bin/bwrap
CUPS_SERVER=/config/.XDG/selkies-cups/cups.sock
CUSTOM_WS_PORT=8082
DISABLE_DRI3=false
DISPLAY=:1
__GL_SYNC_TO_VBLANK=0
HOME=/config
HOSTNAME=6ab8cbc79635
LANG=en_US.UTF-8
LANGUAGE=en_US.UTF-8
LD_PRELOAD=/usr/lib/selkies_input_interposer.so:/opt/lib/libudev.so.1.0.0-fake:/usr/lib/selkies_v4l2_interposer.so
LOGNAME=abc
LSIO_FIRST_PARTY=true
NO_FULL=true
NVIDIA_DRIVER_CAPABILITIES=all
OLDPWD=/
PATH=/usr/local/games:/usr/games:/command:/lsiopy/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
PERL5LIB=/usr/local/bin
PGID=1000
PIXELFLUX_WAYLAND=true
PUID=1000
PULSE_RUNTIME_PATH=/defaults
PWD=/workspace
QT_AUTO_SCREEN_SCALE_FACTOR=0
QT_QPA_PLATFORMTHEME=lxqt
S6_CMD_WAIT_FOR_SERVICES_MAXTIME=0
S6_STAGE2_HOOK=/docker-mods
S6_VERBOSITY=1
SELKIES_ALLOWED_ORIGINS=*
SELKIES_COMMAND_ENABLED=true
SELKIES_ENABLE_BASIC_AUTH=false
SELKIES_ENABLE_DUAL_MODE=false
SELKIES_ENCODER=h264enc,h265enc,vp8enc,vp9enc,av1enc,jpeg
SELKIES_INTERPOSER=/usr/lib/selkies_input_interposer.so
SELKIES_RATE_CONTROL_MODE=crf,cbr
SELKIES_UI_SIDEBAR_SHOW_WEBCAM=true
SELKIES_VIDEO_STREAMING_MODE=false
SELKIES_WEBCAM_ENABLED=true
SELKIES_WEBCAM_INTERPOSER=/usr/lib/selkies_v4l2_interposer.so
SHELL=/bin/bash
START_DOCKER=true
TERM=xterm
TITLE=Ubuntu LXQt
USER=abc
VIRTUAL_ENV=/lsiopy
XDG_CONFIG_DIRS=/etc:/etc/xdg:/usr/share
XDG_MENU_PREFIX=lxqt-
XDG_RUNTIME_DIR=/config/.XDG
```

`HOME=/config`, `USER=abc`, `LOGNAME=abc`, `SHELL=/bin/bash`,
`LANG=en_US.UTF-8`, `PWD=/workspace` — every variable from the task brief is
present, and the process still runs as `abc` (the `exec s6-setuidgid abc`
line is untouched).

### 4. sshd service, same minimal environment

Idle gate (`START_SSHD` not `1`):

```
$ timeout 3 env -i PATH=$MINPATH /custom-services.d/sshd
devbox: START_SSHD is not 1 - sshd stays off (unit idle, no listener)
exit=124        # still idling when the timeout fired: correct
```

Enabled (`-e START_SSHD=1 -e SSH_PUBLIC_KEY=...`, i.e. as the container env
sets it), with a stand-in `/usr/sbin/sshd` that dumps its environment:

```
$ env -i PATH=$MINPATH /custom-services.d/sshd
=== fake ttyd: pwd ===
/
=== fake ttyd: env | sort ===
HOME=/config
LANG=en_US.UTF-8
LOGNAME=abc
PWD=/
SHELL=/bin/bash
USER=abc
$ ls -ld /config/.ssh && ls -l /config/.ssh/authorized_keys && cat /config/.ssh/authorized_keys
drwx------ 2 abc abc 4096 /config/.ssh
-rw------- 1 abc abc   22 /config/.ssh/authorized_keys
ssh-ed25519 AAAAprobe
```

The key lands as `abc:abc` in `/config/.ssh` (`abc`'s real home). Before the
change `HOME` was empty here.

## Behaviour note (found while verifying)

`with-contenv` **replaces** the environment with `/run/s6/container_environment/`;
it does not merge the caller's environment into it:

```
$ env -i FOO=bar PATH=/usr/bin:/bin /usr/bin/with-contenv sh -c 'echo FOO=[$FOO]; echo HOME=[$HOME]'
FOO=[]
HOME=[/config]
```

So every variable these two services read must be a container env var. It is:
`START_SSHD` / `SSH_PUBLIC_KEY` come from the compose `environment:` block, and
they do reach the script (proved in §4). This is a property of the fix to keep
in mind when adding new knobs — export them to the container, not just to the
service.

## What I did not run

- **No full image build** (as instructed: multi-GB). The probe image has the
  two changed files and the same permissions, not the apt layer, mise setup or
  the rest of `Dockerfile.devbox`.
- **No real ttyd and no browser**: ttyd and `/usr/sbin/sshd` were stand-ins that
  dump `env`/`pwd`; the evidence is the environment at the point just before
  each `exec`, which is what the fix changes. The values handed to the real
  binaries (`-p 7681 -W bash -l`, `-D -e`) are unchanged by this commit.
- **Not tested on the live VPS container.** Verification ran in the probe
  container with `-e PUID=1000 -e PGID=1000` and `/config` + `/workspace`
  mounts, which matches the compose settings, but the deployed image has not
  been rebuilt.
- `sshd` was exercised only up to the `exec`; no connection was attempted
  (openssh-server is not in the base probe image, which is also why the probe
  had to create `/etc/ssh/sshd_config.d` — the real devbox image provides it by
  installing the package).