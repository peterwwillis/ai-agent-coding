# Runs in the Colima VM
DOCKER_CONTEXT := colima-ai-agent-1
DOCKER_NETWORK_NAME = ai-agent-lab

DOCKER_CONTAINER_NAME = opencode
DOCKER_CONTAINER_TAG = latest

DOCKER_COMPOSE_SHELL_BIN = sh
DOCKER_BUILD_CONTEXT = ../../
DOCKERFILE = Dockerfile.opencode
