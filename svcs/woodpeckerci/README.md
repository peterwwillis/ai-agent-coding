# Woodpecker CI

Lightweight and fast CI/CD platform with native Docker support.

## Access

- **Web UI**: http://localhost:18000 (direct) or https://woodpeckerci.localhost (via Caddy)
- **gRPC**: Port 19000 (agent communication)

## Quick Start

```bash
# Copy and edit environment variables
cp .env.example .env
$EDITOR .env

# Start the service
make up

# View logs
make logs

# Stop the service
make down
```

## Prerequisites

1. **Create a Gitea/Codeberg OAuth2 Application**:
   - Go to https://codeberg.org/user/settings/applications
   - Create a new OAuth2 application
   - Set the redirect URL to: `https://woodpeckerci.localhost/oauth2/codeberg`

2. **Generate an agent secret**:
   ```bash
   openssl rand -hex 32
   ```

3. **Configure Caddy reverse proxy** (if using subdomain access):
   - Add HOST/PORT entries to `~/aia1/svcs/reverse-proxy/caddy/.env`
   - Run `make caddy-reload` in `svcs/reverse-proxy/caddy/`

## Architecture

- **Server**: Handles web UI, API, and coordinates pipeline execution
- **Agent**: Executes pipeline steps as Docker containers

Both components communicate via gRPC on port 9000.

## Data Persistence

- Server data: `woodpecker-server-data` volume (SQLite database, user/project info)
- Agent config: `woodpecker-agent-config` volume

## Security Notes

- The agent requires Docker socket access to run pipeline containers
- Keep your `WOODPECKER_AGENT_SECRET` secure - it authenticates agent-server communication
- OAuth2 credentials should be kept secret and never committed to version control
