#!/bin/bash
# Read the live public ref with a clean Git configuration.
set -euo pipefail
ref=refs/heads/main
row=$(env -i HOME=/nonexistent PATH=/usr/bin:/bin GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 \
    GIT_CONFIG_GLOBAL=/dev/null /usr/bin/git -C / ls-remote --exit-code \
    https://github.com/Arcanada-one/scrutator.git "$ref")
sha="${row%%$'\t'*}"
[[ "$sha" =~ ^[0-9a-f]{40}$ && "$row" == "$sha"$'\t'"$ref" ]]
printf '%s\n' "$sha"
