# RESULT — devbox compose falls back to the Dockerfile agent default

Task: `fix(devbox): compose falls back to the Dockerfile agent default`
Branch: `feature/fix-devbox-compose-defaults`
Fix commit: **e14822ca13ac53a15dbec2ac8728e8b1352b2aea** (`e14822c`)
Based on `main` @ `39ab619`.

## Problem

`docker compose` interpolates the whole file for *every* command, so
`MISE_AGENTS: "${MISE_AGENTS:?...}"` in `svcs/devbox/docker-compose.yml` made any
`docker compose ...` run in `svcs/devbox` fail at parse time when the variable was
unset — including the VPS deployment's `docker compose build`, which does not go
through `make`.

## Diff summary

```
 svcs/devbox/Dockerfile.devbox  | 18 ++++++++++++++----
 svcs/devbox/Makefile.inc       | 23 +++++++++++-----------
 svcs/devbox/docker-compose.yml | 11 +++++++----
 3 files changed, 33 insertions(+), 19 deletions(-)
```

- `svcs/devbox/Dockerfile.devbox` — `ARG MISE_AGENTS` now carries the toolchain
  list as its **quoted** default, and the `test -n` guard stays as the failure
  signal (message reworded: an empty value is now always an explicit
  `--build-arg MISE_AGENTS=` override).
- `svcs/devbox/docker-compose.yml` — build arg is a null value
  (`MISE_AGENTS:`), which passes the variable through only when it is set.
  Comment corrected: a bare `docker compose up` no longer fails on purpose, and
  the `"${MISE_AGENTS:-}"` trap is called out.
- `svcs/devbox/Makefile.inc` — duplicate `?=` list removed; the variable is
  exported / turned into `--build-arg` only when it is non-empty
  (`ifneq ($(strip $(MISE_AGENTS)),)`), so an empty value can never override the
  image default with `""`.

## Authoritative tool list

The single copy lives in **`svcs/devbox/Dockerfile.devbox`**:

```
ARG MISE_AGENTS="claude-code pi node@20 npm:npm@10.8.2 gh jq yq"
```

(7 mise tool specs.) `docker-compose.yml` and `Makefile.inc` no longer repeat it;
setting `MISE_AGENTS` in the environment / on the make command line overrides it.

### Why the default is quoted — a trap found and fixed here

`ARG MISE_AGENTS=claude-code pi node@20 ...` (unquoted) is **silently
truncated by BuildKit at the first space**. A probe build printed
`MISE_AGENTS=[claude-code]`, `word count=1`: the image would have shipped with
one agent and no error. The guard does not catch it, because the truncated value
is non-empty. Quoting the default is therefore mandatory, not cosmetic — see
verification 4a vs 4b.

## Verification (actual command output)

Note on method: the harness permission wrapper refuses `env -u NAME cmd`
(indirection rule), so the unset case is produced with `unset MISE_AGENTS` in the
same shell before the command — equivalent, the variable is absent from the
environment either way. All commands run in `svcs/devbox/` on this worktree.

### 1. `docker compose config` with `MISE_AGENTS` unset — exit 0, no build arg

```
$ unset MISE_AGENTS; docker compose config
name: devbox
services:
  devbox:
    build:
      context: /home/peterw/termic/tasks/ai-agent-coding/fix-devbox-compose-defaults
      dockerfile: svcs/devbox/Dockerfile.devbox
      target: webtop
    container_name: devbox
    environment:
      PGID: "1000"
      PUID: "1000"
      PW_TEST_CONNECT_WS_ENDPOINT: ws://playwright:3000/
      SSH_PUBLIC_KEY: ""
      START_SSHD: ""
      TZ: Etc/UTC
    image: devbox:latest
    networks:
      ai-agent-lab: null
    stdin_open: true
    tty: true
    volumes:
      - type: bind
        source: /home/peterw/git
        target: /workspace/git
        read_only: true
        bind: {}
      - type: bind
        source: /home/peterw/aia1
        target: /workspace/aia1
        bind: {}
      - type: volume
        source: devbox_config
        target: /config
        volume: {}
      - type: volume
        source: devbox_ssh_host_keys
        target: /var/lib/ssh-host-keys
        volume: {}
    working_dir: /workspace
networks:
  ai-agent-lab:
    name: ai-agent-lab
    external: true
volumes:
  devbox_config:
    name: devbox_devbox_config
  devbox_ssh_host_keys:
    name: devbox_devbox_ssh_host_keys
exit=0
```

There is no `args:` key at all in the rendered build section:

```
occurrences of MISE_AGENTS in rendered config: 0
occurrences of 'args' in rendered config: 0
```

### 2. `MISE_AGENTS='claude-code pi' docker compose config` — exit 0, arg rendered

```
$ MISE_AGENTS='claude-code pi' docker compose config | sed -n '/^  devbox:/,/^    container_name/p'
  devbox:
    build:
      context: /home/peterw/termic/tasks/ai-agent-coding/fix-devbox-compose-defaults
      dockerfile: svcs/devbox/Dockerfile.devbox
      args:
        MISE_AGENTS: claude-code pi
      target: webtop
    container_name: devbox
config exit=0
```

Informational contrast — a variable that is *set but empty* is forwarded as `""`
(this is the case the design deliberately avoids; `Makefile.inc` never exports an
empty value):

```
$ MISE_AGENTS= docker compose config | sed -n '/^  devbox:/,/^    target/p'
      args:
        MISE_AGENTS: ""
```

### 3. `make -n` with `MISE_AGENTS` unset — exit 0, no empty `--build-arg`

```
$ unset MISE_AGENTS; make -n build; echo "exit=$?"
if ! docker compose 2>/dev/null 1>/dev/null ; then \
	docker compose ; \
	echo "" ; \
	echo "Error: you need to install the docker-compose plugin" ; \
	exit 1 ; \
fi
docker -c colima-ai-agent-1 compose  build --progress plain 
exit=0
```

```
$ unset MISE_AGENTS; make -n docker-build; echo "exit=$?"
export USER="$(id -un)" ; \
export UID="$(id -u)" ; \
export GID="$(id -g)" ; \
if [ -n "webtop:latest webtop:webtop shell:shell" ] ; then \
	for spec in webtop:latest webtop:webtop shell:shell ; do \
		docker -c colima-ai-agent-1 build \
			--progress=plain \
			-f Dockerfile.devbox \
			--build-arg USER="$USER" \
			--build-arg UID="$UID" \
			--build-arg GID="$GID" \
			--target "${spec%%:*}" \
			-t devbox:"${spec##*:}" \
			${DOCKER_BUILD_CONTEXT:-.} \
			 || exit 1 ; \
	done ; \
else \
	docker -c colima-ai-agent-1 build \
		--progress=plain \
		-f Dockerfile.devbox \
		--build-arg USER="$USER" \
		--build-arg UID="$UID" \
		--build-arg GID="$GID" \
		-t devbox:latest \
		${DOCKER_BUILD_CONTEXT:-.} \
		 ; \
fi
exit=0

empty --build-arg MISE_AGENTS= occurrences: 0
```

Set case still works (override):

```
$ MISE_AGENTS='claude-code pi' make -n docker-build | grep 'MISE_AGENTS'
			--build-arg MISE_AGENTS="claude-code pi" || exit 1 ; \
		--build-arg MISE_AGENTS="claude-code pi" ; \
```

And the export path that feeds compose:

```
$ MISE_AGENTS='claude-code pi' make --eval='envcheck: ; @printenv MISE_AGENTS || echo "<not in child env>"' envcheck
claude-code pi
$ unset MISE_AGENTS; make --eval='envcheck: ; @printenv MISE_AGENTS || echo "<not in child env>"' envcheck
<not in child env>
```

### 4. Proof that the ARG default reaches the RUN layer (throwaway probe, not in the repo)

Probe files lived in `~/.cache/tmp/mise-arg-probe-7dbb9256/` and are deleted;
base image was a local alpine, so nothing was pulled. The `ARG` line and the
guard are copied **verbatim** from `svcs/devbox/Dockerfile.devbox`
(`diff` of the two `ARG` lines: identical). The long builder-echo of the `RUN`
line is elided below; the echoed `$MISE_AGENTS` values are verbatim.

```dockerfile
# Throwaway probe: does the ARG default actually reach the RUN layer, and does
# an explicit empty --build-arg trip the guard? Mirrors the real Dockerfile
# lines verbatim (ARG default + test -n guard). Not part of any repo.
FROM patchprobe:latest

ARG MISE_AGENTS="claude-code pi node@20 npm:npm@10.8.2 gh jq yq"
RUN set -eux \
    ; mkdir -p /etc/mise \
    ; test -n "$MISE_AGENTS" || { \
        echo "ERROR: MISE_AGENTS is empty. The agent toolchain defaults to the" >&2 ; \
        echo "       ARG MISE_AGENTS in svcs/devbox/Dockerfile.devbox; an empty" >&2 ; \
        echo "       value was passed explicitly (--build-arg MISE_AGENTS=)." >&2 ; \
        echo "       Drop the override or give it a non-empty tool list." >&2 ; \
        exit 1 ; \
      } \
    ; printf 'MISE_AGENTS=[%s]\n' "$MISE_AGENTS" \
    ; printf 'word count=%s\n' "$(printf '%s\n' "$MISE_AGENTS" | wc -w)"
```

**4a. The trap — the same ARG *unquoted*, with no build args:**

```
$ docker build --progress=plain -t mise-arg-probe:default .
#5 [2/2] RUN ... test -n "claude-code" || { ... }
#5 0.269 + test -n claude-code
#5 0.270 MISE_AGENTS=[claude-code]
#5 0.273 word count=1
build exit=0            <-- truncation is silent: no error, one tool instead of seven
```

**4b. Correct form — quoted default, no build args:**

```
$ docker build --no-cache --progress=plain -t mise-arg-probe:quoted .
#5 0.181 + printf 'MISE_AGENTS=[%s]\n' 'claude-code pi node@20 npm:npm@10.8.2 gh jq yq'
#5 0.181 MISE_AGENTS=[claude-code pi node@20 npm:npm@10.8.2 gh jq yq]
#5 0.183 + printf 'word count=%s\n' 7
#5 0.183 word count=7
build exit=0
```

**4c. Compose null-value arg, `MISE_AGENTS` unset — default reaches the layer.**
Probe `docker-compose.yml` (`args: MISE_AGENTS:` — the exact spelling now in the
repo file):

```yaml
services:
  probe:
    build:
      context: .
      args:
        MISE_AGENTS:
```

```
$ unset MISE_AGENTS; docker compose build --no-cache --progress=plain
#6 0.204 + printf 'MISE_AGENTS=[%s]\n' 'claude-code pi node@20 npm:npm@10.8.2 gh jq yq'
#6 0.204 MISE_AGENTS=[claude-code pi node@20 npm:npm@10.8.2 gh jq yq]
#6 0.206 word count=7
compose build exit=0
```

**4d. Compose null-value arg, `MISE_AGENTS='claude-code pi'` — override wins:**

```
$ MISE_AGENTS='claude-code pi' docker compose build --no-cache --progress=plain
#6 0.165 MISE_AGENTS=[claude-code pi]
#6 0.167 word count=2
exit=0
```

**4e. Explicit empty `--build-arg` — the guard still fires (non-zero):**

```
$ docker build --no-cache --progress=plain --build-arg MISE_AGENTS= -t mise-arg-probe:empty .
...
ERROR: failed to build: failed to solve: process "/bin/sh -c set -eux     ; mkdir -p /etc/mise     ; test -n \"$MISE_AGENTS\" || { ... } ..." did not complete successfully: exit code: 1
build exit=1
```

**Extra: the real Dockerfile parses cleanly** (check mode, no build):

```
$ docker build --check -f svcs/devbox/Dockerfile.devbox .
#1 [internal] load build definition from Dockerfile.devbox
#1 transferring dockerfile: 9.71kB done
#2 [internal] load metadata for lscr.io/linuxserver/webtop:ubuntu-lxqt
Check complete, no warnings found.
exit=0
```

### Full `docker compose build` — NOT run

Deliberately skipped: the webtop image is ~6.2 GB locally / multi-GB to rebuild on
the colima VM and is unrelated to this parse-time fix. The ARG/guard behaviour it
depends on is proven by the probe stages above plus the real-file
`docker build --check`.

## Noticed, deliberately not changed (out of scope)

1. **`ARG` defaults vs. `ENV` in this image.** The default only exists for the
   build. If anything at runtime expects `MISE_AGENTS`, a quoted ARG is not
   visible as an env var — nothing in the repo reads it at runtime today, so no
   action taken.
2. **Stale comment above the mise install block.** It says "adding or dropping a
   tool is a change in that tree [env/container/devbox/mise-tools], not in this
   Dockerfile". For the *agent* toolchain that was already untrue before this
   change (both the old build-arg and the new ARG default pass
   `MISE_INSTALL_TOOLS="$MISE_AGENTS"`, overriding the symlink set), and it is
   now more visibly untrue since the list literally lives in the Dockerfile.
   Worth a follow-up comment fix; not touched here.
3. **`MISE_AGENTS=` set-but-empty in the environment still forwards `""`** via
   compose's null-value passthrough, which overrides the image default and trips
   the guard. Compose has no spelling for "pass only if non-empty"; `Makefile.inc`
   now guarantees make never exports an empty value, and the guard error says
   what happened. A stray `export MISE_AGENTS=` in a shell profile would surface
   as a clear build error, not a silent no-agent image.
4. **The devbox image's agent list differs from the host's**
   (`env/local/linux/thinkpad/user/mise-agents/Makefile.inc`), which additionally
   installs gemini-cli, copilot, qwen-code, cline and opencode. Pre-existing
   divergence between laptop and image; out of scope.
5. **`docker compose` interpolation still runs for every command** in this
   project — fine now, but any future `:?` here reintroduces the same
   parse-time failure for non-make callers.