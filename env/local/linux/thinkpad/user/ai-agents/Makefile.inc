# Agent CLIs are installed by the sibling mise-agents module, which includes
# the shared tool list in make/agents-tools.Makefile.inc.
AGENTS_MISE_MODULE = ../mise-agents

# Global instruction file chunks, authored-skill links and per-agent shims are
# all applied by bin/agents-install.sh (see make/agents.Makefile).
# Instruction files that already exist are only replaced when the caller passes
# AGENTS_INSTALL_FLAGS=--replace:
#   make install AGENTS_INSTALL_FLAGS=--replace
