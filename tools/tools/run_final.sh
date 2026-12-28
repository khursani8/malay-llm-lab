#!/bin/bash
# Robust launcher: the training unit is a persistent systemd service.
# (The old nested-systemd-run version silently no-opped when triggered from a timer.)
exec systemctl --user start minimind-final.service
