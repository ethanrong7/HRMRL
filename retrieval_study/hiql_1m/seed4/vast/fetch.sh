set -euo pipefail
umask 077
cd "$(dirname "$0")/data"
while read -r hash file; do
    if ! echo "$hash  $file" | sha256sum --status -c - 2>/dev/null; then
        curl --retry 3 --connect-timeout 15 -fsSL "https://rail.eecs.berkeley.edu/datasets/ogbench/$file" -o "$file.partial"
        echo "$hash  $file.partial" | sha256sum -c -
        mv "$file.partial" "$file"
    fi
    echo "Verified $file"
done < ../data.sha256
sha256sum -c ../data.sha256
touch ../data.ok
