
install: install-waydroid-ubuntu install-sway-conf install-user-service update-user-systemd

install-waydroid-ubuntu:
	./waydroid-ubuntu-installer.sh
	sudo apt install weston sway wayvnc
	sudo ufw allow in on waydroid0
	sudo ufw route allow in on waydroid0
	sudo systemctl enable --now waydroid-container
	sudo apt install scrcpy

install-sway-conf:
	mkdir -p ~/.config/sway
	cp sway-waydroid-headless.conf ~/.config/sway/waydroid-headless.conf

install-user-service:
	mkdir -p ~/.config/systemd/user/
	cp waydroid-headless.service ~/.config/systemd/user/waydroid-headless.service

# NOTE: Tons of bugs in wayvnc; if you try to use a config file, it just
# 		segfaults on Ubuntu 24.04.
#install-wayvnc-config:
#	mkdir -p ~/.config/wayvnc
#	cp wayvnc-headless.conf ~/.config/wayvnc/headless.conf

update-user-systemd:
	systemctl --user daemon-reload
	systemctl --user enable --now waydroid-headless.service
