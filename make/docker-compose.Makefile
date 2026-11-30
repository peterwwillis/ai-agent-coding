
.PHONY: up down restart run shell ps build network logs

ifeq ($(OS),Windows_NT)
	TARGETOS := windows
else ifeq ($(shell uname -s),Linux)
	TARGETOS := linux
else
	TARGETOS := macos
endif

USER := $(shell id -un)
UID := $(shell id -u)
GID := $(shell id -g)

HELP_TARGET := help
UP_TARGET := up
DOWN_TARGET := down
RESTART_TARGET := restart
RUN_TARGET := run
SHELL_TARGET := shell
PS_TARGET := ps
UPDATE_TARGET := update
BUILD_TARGET := build
NETWORK_TARGET := network


-include Makefile.inc
export DOCKER_NETWORK_NAME DOCKER_CONTAINER_NAME DOCKER_BUILD_CONTEXT DOCKER_COMPOSE_FILE DOCKERFILE

ifeq ($(DEBUG),1)
	DOCKER_ARGS += --debug
endif

# Set docker context if specified
ifneq ($(DOCKER_CONTEXT),)
	DOCKER_ARGS += -c $(DOCKER_CONTEXT)
endif

# Add docker compose file arg if specified
ifneq ($(DOCKER_COMPOSE_FILE),)
	DOCKER_COMPOSE_ARGS += -f $(DOCKER_COMPOSE_FILE)
endif

# Add docker compose --env-file
ifneq ($(DOCKER_COMPOSE_ENV_FILE),)
	DOCKER_COMPOSE_ARGS += --env-file $(DOCKER_COMPOSE_ENV_FILE)
endif

DOCKER_COMPOSE_SHELL_BIN ?= bash -l

all: $(HELP_TARGET)

help:
	@echo "Targets:"
	@echo "    up					Runs 'docker compose up'"
	@echo "    down				Runs 'docker compose down'"
	@echo "    restart				Runs 'docker compose restart'"
	@echo "    run					Runs 'docker run --rm -it $(DOCKER_CONTAINER_NAME)'"
	@echo "    shell				Runs 'docker exec -it $(DOCKER_CONTAINER_NAME) bash'"
	@echo "    ps					Runs 'docker compose ps'"
	@echo "    logs				Runs 'docker compose logs -f'"
	@echo "    network				Makes docker network ($(DOCKER_NETWORK_NAME))"
	@echo "    build				Runs 'docker compose build"
	@echo "    update				Checks compose file for image, pulls it"
	@echo "    docker-build			Runs 'docker build"
	@echo "					(DOCKER_BUILD_TARGETS: $(DOCKER_BUILD_TARGETS))"

dc-prereq:
	@if ! docker compose 2>/dev/null 1>/dev/null ; then \
		docker compose ; \
		echo "" ; \
		echo "Error: you need to install the docker-compose plugin" ; \
		exit 1 ; \
	fi

network:
	if [ -n "$(DOCKER_NETWORK_NAME)" ] ; then \
		network_id="$$(docker network ls -q --filter "name=$(DOCKER_NETWORK_NAME)" --filter driver=bridge)" ; \
		if [ -z "$$network_id" ] ; then \
			docker $(DOCKER_ARGS) network create --driver bridge --attachable $(DOCKER_NETWORK_NAME) ; \
		fi ; \
	fi

up: dc-prereq $(NETWORK_TARGET)
	USER="$$(id -un)" UID="$$(id -u)" GID="$$(id -g)" \
	docker $(DOCKER_ARGS) compose $(DOCKER_COMPOSE_ARGS) up -d --remove-orphans $(DOCKER_COMPOSE_UP_ARGS)

down: dc-prereq 
	USER="$$(id -un)" UID="$$(id -u)" GID="$$(id -g)" \
	docker $(DOCKER_ARGS) compose $(DOCKER_COMPOSE_ARGS) down $(DOCKER_COMPOSE_DOWN_ARGS)

restart: dc-prereq $(NETWORK_TARGET)
	USER="$$(id -un)" UID="$$(id -u)" GID="$$(id -g)" \
	docker $(DOCKER_ARGS) compose $(DOCKER_COMPOSE_ARGS) restart $(DOCKER_COMPOSE_RESTART_ARGS)

run: $(UP_TARGET)
	docker $(DOCKER_ARGS) run --rm -it $(DOCKER_CONTAINER_NAME) $(DOCKER_COMPOSE_RUN_ARGS)

shell: $(UP_TARGET)
	docker $(DOCKER_ARGS) exec -it -u "$(USER)" $(DOCKER_CONTAINER_NAME) $(DOCKER_COMPOSE_SHELL_BIN)

exec: $(UP_TARGET)
	docker $(DOCKER_ARGS) exec -u "$(USER)" $(DOCKER_CONTAINER_NAME) $(DOCKER_COMPOSE_EXEC_ARGS)

ps: dc-prereq
	docker $(DOCKER_ARGS) compose $(DOCKER_COMPOSE_ARGS) ps

logs: dc-prereq $(UP_TARGET)
	docker $(DOCKER_ARGS) compose $(DOCKER_COMPOSE_ARGS) logs -f $(DOCKER_COMPOSE_LOGS_ARGS)

# Use 'yq' to get the container image names and 'docker pull' them
update:
	@if [ -n "$(DOCKER_COMPOSE_FILE)" ] ; then \
		composefile="$(DOCKER_COMPOSE_FILE)" ; \
	elif [ -e docker-compose.yml ] ; then \
		composefile="docker-compose.yml" ; \
	else \
		echo "ERROR: please set DOCKER_COMPOSE_FILE" ; exit 1 ; \
	fi ; \
	imgnames="$$( yq .services.*.image "$$composefile" )" ; \
	[ -n "$$imgnames" ] || { echo "ERROR: no imagenames found!" ; exit 1 ; } ; \
	for img in $$imgnames ; do \
		docker $(DOCKER_ARGS) pull "$$img"; \
	done

build: dc-prereq
	docker $(DOCKER_ARGS) compose $(DOCKER_COMPOSE_ARGS) build --progress plain $(DOCKER_COMPOSE_BUILD_ARGS)

# Multi-image services list their Dockerfile targets in Makefile.inc as
# "target:tag" pairs, e.g. DOCKER_BUILD_TARGETS = webtop:latest shell:shell
# Empty (the default) keeps the single-image build below.
docker-build:
	export USER="$$(id -un)" ; \
	export UID="$$(id -u)" ; \
	export GID="$$(id -g)" ; \
	if [ -n "$(DOCKER_BUILD_TARGETS)" ] ; then \
		for spec in $(DOCKER_BUILD_TARGETS) ; do \
			docker $(DOCKER_ARGS) build \
				--progress=plain \
				-f $(DOCKERFILE) \
				--build-arg USER="$$USER" \
				--build-arg UID="$$UID" \
				--build-arg GID="$$GID" \
				--target "$${spec%%:*}" \
				-t $(DOCKER_CONTAINER_NAME):"$${spec##*:}" \
				$${DOCKER_BUILD_CONTEXT:-.} \
				$(DOCKER_BUILD_ARGS) || exit 1 ; \
		done ; \
	else \
		docker $(DOCKER_ARGS) build \
			--progress=plain \
			-f $(DOCKERFILE) \
			--build-arg USER="$$USER" \
			--build-arg UID="$$UID" \
			--build-arg GID="$$GID" \
			-t $(DOCKER_CONTAINER_NAME):$(DOCKER_CONTAINER_TAG) \
			$${DOCKER_BUILD_CONTEXT:-.} \
			$(DOCKER_BUILD_ARGS) ; \
	fi
