# waydroid

This installs Waydroid, an Android system, as a local Linux container using LXC. It is effectively running Android natively, so it's very fast, and avoids difficulties of running Android in QEMU or as a Docker container.

This also installs and configures a local wayvnc server as a systemd service, so you can VNC into it.

When the systemd service restarts, Sway will load directly into your application, giving you a dedicated, remote-accessible development environment.

## Connecting with ADB

1. Make sure `waydroid status` shows an IP. Usually it is `192.168.240.112`.
   - If it doesn't, use the `ufw` commands in the Makefile here to allow connections. Then restart the waydroid container and wayvnc service.
2. Run `adb connect <ip address>:5555`. It will error.
3. Connect to wayvnc and it should ask if you want to allow connections. Click 'Allow'.
4. Now you can run `adb connect ..` again and it should be connected.


## Run Your Custom App

Once your application is compiled into an APK, installing it into this headless environment is exactly like sideloading on a physical device.

### Install the APK:

```
waydroid app install /path/to/your_app.apk
```

This will also work to update an app in-place.


### Launch it directly

If you want the headless container to only display your app instead of the full Android home screen, change the exec command in your `~/.config/sway/headless.conf` file:

- Change this:
  ```
  exec waydroid show-full-ui
  ```

- To this:
  ```
  exec waydroid app launch com.yourdomain.yourapp
  ```

### Uninstall the APK

```
$ waydroid app list # find package name
$ waydroid app remove <package_name>
```

