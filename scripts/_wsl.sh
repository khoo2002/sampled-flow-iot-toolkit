#!/bin/bash
# usage: scripts/_wsl.sh <command...>   runs inside repo with venv
cd .
source ~/.venvs/iotdrift/bin/activate
exec "$@"
