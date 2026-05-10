#!/bin/bash
set -euo pipefail

SSH_HOST_KEYS_DIR="/var/lib/ssh-host-keys"
DEVBOX_USER="${DEVBOX_USER:-devbox}"

mkdir -p "$SSH_HOST_KEYS_DIR"

# Generate or restore SSH host keys
if [ -z "$(ls -A "$SSH_HOST_KEYS_DIR" 2>/dev/null)" ]; then
    ssh-keygen -A
    cp -a /etc/ssh/ssh_host_* "$SSH_HOST_KEYS_DIR/"
else
    cp -a "$SSH_HOST_KEYS_DIR"/ssh_host_* /etc/ssh/
fi
chmod 600 /etc/ssh/ssh_host_*_key 2>/dev/null || true
chmod 644 /etc/ssh/ssh_host_*_key.pub 2>/dev/null || true

if [ "${START_SSHD:-}" = "1" ]; then
    echo "Starting SSH daemon..."
    mkdir -p /var/run/sshd

    # Explicit config: no empty passwords, password auth enabled, pubkey auth enabled
    cat > /etc/ssh/sshd_config.d/10-devbox.conf <<EOF
PermitEmptyPasswords no
PasswordAuthentication yes
PubkeyAuthentication yes
EOF

    # Setup authorized_keys if SSH_PUBLIC_KEY is provided
    if [ -n "${SSH_PUBLIC_KEY:-}" ]; then
        USER_HOME=$(eval echo "~$DEVBOX_USER")
        mkdir -p "$USER_HOME/.ssh"
        chmod 700 "$USER_HOME/.ssh"
        echo "$SSH_PUBLIC_KEY" > "$USER_HOME/.ssh/authorized_keys"
        chmod 600 "$USER_HOME/.ssh/authorized_keys"
        chown -R "$DEVBOX_USER:$DEVBOX_USER" "$USER_HOME/.ssh"
    fi

    /usr/sbin/sshd
    echo "SSHD started on port 22"
fi

# Drop to devbox user and execute original command
exec gosu "$DEVBOX_USER" "$@"
