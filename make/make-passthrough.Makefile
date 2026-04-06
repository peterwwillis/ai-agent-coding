
%:
	set -eu ; \
	for t in * ; do \
		if [ -d "$$t" ] ; then \
			echo "Running: 'make -C $$t $@'" ; \
			make -C $$t $@ ; \
		fi ; \
	done
