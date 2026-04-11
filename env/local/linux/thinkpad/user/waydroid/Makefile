
install: install-waydroid-ubuntu install-sway-conf install-user-service update-user-systemd

install-waydroid-ubuntu:
	./waydroid-ubuntu-installer.sh
	sudo apt install weston sway wayvnc
	sudo systemctl enable --now waydroid-container

install-sway-conf:
	mkdir -p ~/.config/sway
	cp sway-waydroid-headless.conf ~/.config/sway/waydroid-headless.conf

install-user-service:
	mkdir -p ~/.config/systemd/user/
	cp waydroid-headless.service ~/.config/systemd/user/waydroid-headless.service

install-wayvnc-config:
	mkdir -p ~/.config/wayvnc
	cp wayvnc-config ~/.config/wayvnc/config

update-user-systemd:
	systemctl --user daemon-reload
	systemctl --user enable --now waydroid-headless.service
