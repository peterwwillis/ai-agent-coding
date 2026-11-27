# Agent CLIs come from the sibling mise-agents module (shared tool list).
AGENTS_MISE_MODULE = ../mise-agents

# macOS has no pkexec/polkit runner equivalent here; privileged steps are done
# by hand. Everything in bin/agents-install.sh is unprivileged, so it works the
# same on both hosts.
