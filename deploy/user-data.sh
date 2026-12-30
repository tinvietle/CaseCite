#!/bin/bash
# First boot of an Ubuntu 24.04 server: install Docker and switch the server off after six hours.
# The instance is launched with "shutdown behaviour = terminate", so a forgotten server deletes itself.
set -eux
shutdown -h +360
apt-get update
apt-get install -y docker.io docker-compose-v2 docker-buildx unzip
