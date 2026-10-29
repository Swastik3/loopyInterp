#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

hf download ByteDance/Ouro-1.4B --local-dir models/ouro
hf download tomg-group-umd/huginn-0125 --local-dir models/huginn
