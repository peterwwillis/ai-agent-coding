# Every `%:` passthrough Makefile in env/ symlinks here. A failure in one host
# module must not hide the rest, so the loop records failures, keeps going, and
# fails once at the end (silently skipping everything after the first module,
# which is how mise-agents never reached the devbox image).
%:
	set -u ; \
	failed='' ; \
	for t in * ; do \
		if [ -d "$$t" ] ; then \
			echo "Running: 'make -C $$t $@'" ; \
			make -C "$$t" "$@" || failed="$$failed $$t" ; \
		fi ; \
	done ; \
	if [ -n "$$failed" ] ; then \
		echo "ERROR: '$@' failed in:$$failed" >&2 ; \
		exit 1 ; \
	fi