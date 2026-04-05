
GIT_ROOTDIR := $(shell git rev-parse --show-toplevel)

install:
	set -eux ; \
	if ! command -v searxng-mcp ; then \
		$(GIT_ROOTDIR)/bin/get-github-release.sh -o denysvitali -r searxng-mcp -a 'searxng-mcp_$${OS_UCFirst}_$${ARCH}.tar.gz' -x ; \
		mkdir -p ~/.local/bin ; \
		mv searxng-mcp_*.d/searxng-mcp ~/.local/bin/searxng-mcp ; \
		chmod 755 ~/.local/bin/searxng-mcp ; \
		rm -rf searxng-mcp_*.d searxng-mcp_*.tar.gz ; \
	fi
