#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <queries.faa> <db.faa> <out.tsv> [threads]" >&2
    exit 2
fi

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$DIR/bin/crestsearch" ]; then
    bash "$DIR/build.sh"
fi
THREADS="${4:-1}"
exec "$DIR/bin/crestsearch" "$1" "$2" "$3" "$THREADS"
