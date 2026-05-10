#!/usr/bin/env sh
set -eu
docker -c default run -d -p 5000:5000 --name registry registry:2
