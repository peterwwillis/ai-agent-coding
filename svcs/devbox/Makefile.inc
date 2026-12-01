# Runs in the Colima VM
DOCKER_CONTEXT := colima-ai-agent-1
DOCKER_NETWORK_NAME = ai-agent-lab

DOCKER_CONTAINER_NAME = devbox
DOCKER_CONTAINER_TAG = latest

DOCKER_BUILD_CONTEXT = ../../
DOCKERFILE = Dockerfile.devbox

# The image's agent toolchain (mise tool specs) is defined ONCE, as the default
# of `ARG MISE_AGENTS` in Dockerfile.devbox. Nothing here repeats the list: if
# this variable is set, it overrides the image default; if it is unset, nothing
# is passed and the Dockerfile default applies. Both paths matter:
#   - DOCKER_BUILD_ARGS below feeds the raw `docker build` targets,
#   - exporting it feeds docker-compose.yml, whose `MISE_AGENTS:` build arg is a
#     null value that only passes the variable through when it is set.
# Never export or pass it when empty: an empty --build-arg MISE_AGENTS= would
# override the Dockerfile default with "" and trip the build's guard.
# Override per build with, e.g.
#   make docker-build MISE_AGENTS="claude-code pi dolt"
ifneq ($(strip $(MISE_AGENTS)),)
export MISE_AGENTS
DOCKER_BUILD_ARGS += --build-arg MISE_AGENTS="$(MISE_AGENTS)"
endif

# Two images from one Dockerfile: the Selkies desktop (also tagged latest, so
# docker-compose.yml and the VPS catalog are unchanged) and a plain bash shell.
DOCKER_BUILD_TARGETS = webtop:latest webtop:webtop shell:shell
