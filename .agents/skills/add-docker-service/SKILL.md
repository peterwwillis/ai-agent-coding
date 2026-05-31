---
name: add-docker-service
description: Add a new Docker-based service to the svcs/ directory with Makefile, docker-compose, config, README, and Caddy reverse-proxy integration
---

## What I do

I guide the creation of a new Docker-based service in `svcs/<name>/`. I ask questions to determine requirements, research the Docker image online, generate all necessary files following existing patterns, and integrate the service into the Caddy reverse proxy.

## When to use me

Use this when adding any new docker-based service to the `svcs/` directory, whether it's a simple pre-built image or a custom-built service.

## Workflow

### Step 1: Gather Requirements

Use the `question` tool to ask all questions. Group them into logical batches.

**Batch 1 (service identity):**
- Service name (directory name, e.g., `postgres`, `n8n`, `ollama`)
- One-line description of what the service does (for README)

**Batch 2 (docker image):**
- Docker image: pre-built from registry (e.g., `postgres:16`, `nginx:alpine`) OR "custom Dockerfile"
- If pre-built: confirm the image name
- If custom Dockerfile: note what the service needs (runtime, tools, etc.)

**Batch 3 (ports, env vars, volumes):**
- Port mappings (e.g., `5432:5432`)
- Environment variables (key=value pairs, or "none")
- Volume mounts (host paths, named volumes, or "none")
- Any special requirements (GPU access, privileged mode, healthcheck, etc.)

**Batch 4 (networking):**
- Docker context: ask which context to use. The user will choose.
  - If the service is a general service that just needs to be on the Docker network: suggest `colima-ai-agent-1` with `ai-agent-lab` network
  - If the service needs host access (GPU, model files volume-mounted from host, etc.): suggest `default` with no specific network (uses bridge/host)
  - Present both options and let the user decide
- Confirm the network choice: if `ai-agent-lab`, the upstream host for Caddy will be the container name; if `default`/host, the upstream host will be `host.docker.internal`

**Batch 5 (caddy integration):**
- Subdomain name for Caddy (e.g., `n8n`, `postgres`, `ollama`)
- Should this subdomain be protected with basicauth? (some existing services are: terminal, code, vnc; most are not)

### Step 2: Research

Use `searxng_searxng_web_search` and `webfetch` to:

- Find the official Docker image on Docker Hub or GHCR
- Find docker-compose examples for the service
- Identify environment variables, default ports, volume mount conventions
- Check for known issues or special configuration needs

### Step 3: Generate Service Files

Create `svcs/<service-name>/` with these files:

#### Makefile (symlink)

Create a **relative symlink** to the shared Makefile:

```
svcs/<name>/Makefile -> ../../make/docker-compose.Makefile
```

Use the `bash` tool with:
```bash
cd svcs/<name> && ln -sf ../../make/docker-compose.Makefile Makefile
```

#### Makefile.inc

Create with appropriate variables:

```
DOCKER_CONTEXT := <colima-ai-agent-1 OR default>
DOCKER_NETWORK_NAME := ai-agent-lab

DOCKER_CONTAINER_NAME := <service-name>
```

If using a non-default compose file name (e.g., `compose.linux-vulkan.yml`):
```
DOCKER_COMPOSE_FILE := compose.linux-vulkan.yml
```

If building from a local Dockerfile:
```
DOCKER_BUILD_CONTEXT := <. OR ../../ (repo root)>
DOCKERFILE := Dockerfile.<name>
```

#### docker-compose.yml

Follow this template:

```yaml
services:

  <service-name>:
    image: <image:tag>
    container_name: ${DOCKER_CONTAINER_NAME}
    restart: always
    ports:
      - "<host:container>"
    # environment: [...]
    # volumes: [...]
    networks:
      - ai-agent-lab

networks:
  ai-agent-lab:
    external: true
    name: ai-agent-lab
```

- Omit the `networks` block if using `default` context (host/bridge networking)
- Use `extra_hosts: - "host.docker.internal:host-gateway"` if the container needs to reach the host
- For GPU services, add device mounts: `/dev/dri`, `/dev/kfd`, etc.
- Use `build:` section instead of `image:` if building from local Dockerfile

#### README.md

Generate a brief README with:
- Service name and description
- Access URL (port on localhost, or Caddy subdomain)
- Quick start: `make up`, `make down`, `make logs`
- Any important notes (security, data persistence, etc.)

#### Dockerfile (conditional)

Only if the user requested a custom Dockerfile and no suitable pre-built image exists. Search for existing Dockerfiles in the repo (`svcs/devbox/Dockerfile.devbox`, `svcs/opencode/Dockerfile.opencode`, `svcs/mcp-searxng-claude-go/Dockerfile`) for reference patterns. Use multi-stage builds when appropriate.

#### .env (conditional)

Only if the service requires environment variables. Create `svcs/<name>/.env.example` as a template with all variables and their defaults.

#### config/ (conditional)

Only if the service needs configuration files. Create the directory and populate with example config files.

### Step 4: Update Caddy Reverse Proxy

Edit 3 locations in `svcs/reverse-proxy/caddy/`:

#### 4a. Caddyfile - Add subdomain block

Insert the new block after the last service block (after `memos.{$PROXY_DOMAIN}` around line 215). The block goes between the closing `}` of the previous service and the final blank line.

**Unprotected pattern (no basicauth):**
```
<service>.{$PROXY_DOMAIN} {
    import common
    reverse_proxy {$<SERVICE>_HOST}:{$<SERVICE>_PORT} {
        header_up Host {upstream_hostport}
    }
}
```

**Protected pattern (with basicauth):**
```
<service>.{$PROXY_DOMAIN} {
    import common
    basicauth * {
        {$PROXY_AUTH_USER:admin} {$PROXY_AUTH_HASH}
    }
    reverse_proxy {$<SERVICE>_HOST}:{$<SERVICE>_PORT} {
        header_up Host {upstream_hostport}
    }
}
```

**Upstream host auto-detection:**
- If using `ai-agent-lab` network → `<service-name>` (container name)
- If using `default`/host network → `host.docker.internal`

#### 4b. Caddyfile - Add landing page entry

Insert a `<li>` entry in the landing page HTML, between the `memos` entry and the closing `</ul>`. Add it in alphabetical order by service name.

```
<li>
    <a href="https://<service>.{$PROXY_DOMAIN}/">Service Name</a>
    <div class="description">Description of the service</div>
</li>
```

If basicauth is enabled, add the protected span:
```
<a href="https://<service>.{$PROXY_DOMAIN}/">Service Name<span class="protected">(Protected)</span></a>
```

#### 4c. .env.example - Add host/port variables

Add at the end (before any trailing blank lines):
```
<SERVICE>_HOST=<container-name OR host.docker.internal>
<SERVICE>_PORT=<port>
```

#### 4d. Remind the user

Tell the user they must also add the same HOST/PORT entries to their live `.env` file at `~/aia1/svcs/reverse-proxy/caddy/.env`, and then run `make caddy-reload` in `svcs/reverse-proxy/caddy/` to apply the Caddy config changes.

### Step 5: Verify

After all files are created:
1. List all generated files with `ls -la svcs/<name>/`
2. Show the key files: `docker-compose.yml`, `Makefile.inc`, `README.md`
3. Show the Caddy changes: `git diff svcs/reverse-proxy/caddy/Caddyfile svcs/reverse-proxy/caddy/.env.example`
4. Provide a summary with:
   - `cd svcs/<name> && make up` to start the service
   - `cd svcs/reverse-proxy/caddy && make caddy-reload` to apply Caddy changes
   - Reminder to update `~/aia1/svcs/reverse-proxy/caddy/.env` with new HOST/PORT vars
   - DNS reminder: if using a custom domain (not `.localhost`), add subdomain to `/etc/hosts` or configure dnsmasq

## Existing Patterns Reference

### Makefile.inc examples

Simple service (colima VM):
```
DOCKER_CONTEXT := colima-ai-agent-1
DOCKER_NETWORK_NAME := ai-agent-lab
DOCKER_CONTAINER_NAME := <name>
```

Host/GPU service (default context, no network):
```
DOCKER_CONTEXT := default
DOCKER_CONTAINER_NAME := <name>
```

Custom compose file:
```
DOCKER_CONTEXT := default
DOCKER_NETWORK_NAME := ai-agent-lab
DOCKER_CONTAINER_NAME := <name>
DOCKER_COMPOSE_FILE := compose.linux-vulkan.yml
```

Custom Dockerfile build:
```
DOCKER_CONTEXT := colima-ai-agent-1
DOCKER_NETWORK_NAME := ai-agent-lab
DOCKER_CONTAINER_NAME := <name>
DOCKER_BUILD_CONTEXT := ../../
DOCKERFILE := Dockerfile.<name>
```

### docker-compose.yml patterns

**Standard service (colima, ai-agent-lab):** Uses `image:`, `container_name: ${DOCKER_CONTAINER_NAME}`, ports, environment, networks.

**GPU service (host access):** Uses `image:`, device mounts (`/dev/dri`, `/dev/kfd`), no network block, `extra_hosts`.

**Custom build service:** Uses `build:` instead of `image:`, with context and dockerfile path.

### Caddy subdomain blocks

**Unprotected** (ollama, searxng, openwebui, llamacpp-rpc, localai, memos):
```caddy
service.{$PROXY_DOMAIN} {
    import common
    reverse_proxy {$SERVICE_HOST}:{$SERVICE_PORT} {
        header_up Host {upstream_hostport}
    }
}
```

**Protected with basicauth** (terminal, code, vnc):
```caddy
service.{$PROXY_DOMAIN} {
    import common
    basicauth * {
        {$PROXY_AUTH_USER:admin} {$PROXY_AUTH_HASH}
    }
    reverse_proxy {$SERVICE_HOST}:{$SERVICE_PORT} {
        header_up Host {upstream_hostport}
        header_up Connection {http.request.header.Connection}
        header_up Upgrade   {http.request.header.Upgrade}
    }
}
```
The extra `header_up` lines for Connection/Upgrade are only needed for services using WebSocket or long-lived connections (terminal, code, vnc). For regular HTTP services, omit them.
