#!/usr/bin/env bash
# Pull only experiment outputs through a configured SSH alias. Never delete remote files.
set -euo pipefail
umask 077
if [[ $# != 3 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ || ! $2 =~ ^/[-a-zA-Z0-9_./]+$ ]]; then
    echo 'Usage: bash backup.sh SSH_ALIAS REMOTE_WORKER_DIR LOCAL_BACKUP_DIR' >&2
    exit 2
fi
mkdir -p "$3"
rsync -rt --timeout=180 -e 'ssh -o BatchMode=yes -o ForwardAgent=no -o StrictHostKeyChecking=yes' \
    --exclude='.*' --exclude='*.tmp*' --exclude='*.lock' \
    --include='/runs/' --include='/runs/**' --include='/logs/' --include='/logs/**' \
    --include='/*.ok' --include='/requirements.txt' --include='/data.sha256' \
    --exclude='*' "$1:$2/" "$3/"
