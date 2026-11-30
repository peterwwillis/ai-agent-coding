# Runs in the Colima VM
DOCKER_CONTEXT := colima-ai-agent-1
DOCKER_NETWORK_NAME = ai-agent-lab

DOCKER_CONTAINER_NAME = devbox
DOCKER_CONTAINER_TAG = latest

DOCKER_BUILD_CONTEXT = ../../
DOCKERFILE = Dockerfile.devbox

# Agent toolchain baked into the image, as mise tool specs. THIS is the list:
# it is handed to the build as --build-arg MISE_AGENTS (and exported to compose),
# and the Dockerfile fails the build if it arrives empty, so the image cannot
# ship without its agents. Override per build with, e.g.
#   make docker-build MISE_AGENTS="claude-code pi dolt"
MISE_AGENTS ?= claude-code \
               pi \
               node@20 \
               npm:npm@10.8.2 \
               gh \
               jq \
               yq
export MISE_AGENTS
DOCKER_BUILD_ARGS += --build-arg MISE_AGENTS="$(MISE_AGENTS)"

# Two images from one Dockerfile: the Selkies desktop (also tagged latest, so
# docker-compose.yml and the VPS catalog are unchanged) and a plain bash shell.
DOCKER_BUILD_TARGETS = webtop:latest webtop:webtop shell:shell
