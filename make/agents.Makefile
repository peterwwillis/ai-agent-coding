# Agent environment: global instructions, skill set, per-agent shims.
#
# Used from a host module (env/local/<os>/<host>/user/ai-agents/) whose
# Makefile symlinks here and whose Makefile.inc sets AGENTS_MISE_MODULE.
#
#   make check          # verify everything, change nothing (default)
#   make install        # tools + instructions + skills + shims
#   make install-tools  # agent CLIs via the host's mise-agents module
#   make md-apply       # sync global instruction chunks only
#   make skills-install # install pinned upstream skills only
#   make skills-link    # link skills authored in this repo only
#   make shims-apply    # create per-agent instruction shims only
#   make diff           # show what an apply would change

GIT_ROOTDIR ?= $(shell git rev-parse --show-toplevel)
AGENTS_BIN ?= $(GIT_ROOTDIR)/bin
AGENTS_INSTALL_FLAGS ?=

-include Makefile.inc

.DEFAULT_GOAL := check
.PHONY: all check install install-tools md-check md-apply skills-check \
        skills-install skills-link shims-check shims-apply diff

all: check

check:
	$(AGENTS_BIN)/agents-install.sh --check

install: install-tools
	$(AGENTS_BIN)/agents-install.sh --apply $(AGENTS_INSTALL_FLAGS)

install-tools:
	@if [ -n "$(AGENTS_MISE_MODULE)" ]; then \
		$(MAKE) -C $(AGENTS_MISE_MODULE) install ; \
	else \
		echo "no AGENTS_MISE_MODULE set; install agent CLIs with mise yourself" ; \
		echo "shared list: $(GIT_ROOTDIR)/make/agents-tools.Makefile.inc" ; \
	fi

md-check:
	$(AGENTS_BIN)/agents-md-sync.sh --check

md-apply:
	$(AGENTS_BIN)/agents-md-sync.sh --apply

skills-check:
	$(AGENTS_BIN)/agents-skills-install.sh --check

skills-install:
	$(AGENTS_BIN)/agents-skills-install.sh --apply

skills-link:
	$(AGENTS_BIN)/agents-skills-link.sh --apply

shims-check:
	$(AGENTS_BIN)/agents-shims.sh --check

shims-apply:
	$(AGENTS_BIN)/agents-shims.sh --apply $(AGENTS_INSTALL_FLAGS)

# Leading '-' on each line: show every step's drift even when an earlier step
# reports work pending (a bare make would stop at the first non-zero status).
diff:
	-$(AGENTS_BIN)/agents-md-sync.sh --dry-run
	-$(AGENTS_BIN)/agents-shims.sh --check
	-$(AGENTS_BIN)/agents-skills-link.sh --check
	-$(AGENTS_BIN)/agents-skills-install.sh --check
