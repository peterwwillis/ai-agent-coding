# mcp-searxng-claude-go

## About

This directory builds a container for the MCP server 'mcp-searxng-claude-go'.

This isn't really a Docker Compose service. This is a local app that you'll run in Docker, connected to a pipe to your AI agent.

How this works is:
 1. You build the container
 2. You configure your AI agent to run the Docker container locally (MCP in local mode)
 3. You run your AI agent

Once connected, the MCP server connects to a SearXNG service with the secret string. If it connects, you should then be able to run SearXNG searches from your AI agent.



## Build

```
make build
```

## Configure OpenCode

```json
{
  "$schema": "https://opencode.ai/config.json",
  "lsp": {},
  "mcp": {
      "searxng": {
          "type": "local",
          "command": ["docker", "run", "--rm", "-i", "--network", "ai-agent-lab", "--env", "SEARXNG_SECRET=password", "--env", "SEARXNG_URL=http://searxng:8080", "mcp-searxng-claude-go-mcp-searxng:latest"],
          "enabled": true
      }
  }
}
```
