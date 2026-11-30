# Runs in the Colima VM
DOCKER_CONTEXT := colima-ai-agent-1
DOCKER_NETWORK_NAME = ai-agent-lab

DOCKER_CONTAINER_NAME = devbox
DOCKER_CONTAINER_TAG = latest

DOCKER_BUILD_CONTEXT = ../../
DOCKERFILE = Dockerfile.devbox

# Two images from one Dockerfile: the Selkies desktop (also tagged latest, so
# docker-compose.yml and the VPS catalog are unchanged) and a plain bash shell.
DOCKER_BUILD_TARGETS = webtop:latest webtop:webtop shell:shell
