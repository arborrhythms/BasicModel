#!/bin/sh
# Record this checkout's pushed main as the superproject's pointer, and push
# the superproject: one commit there that touches only this submodule's path.
# Run by `make submit` and `make push` after their push has succeeded.
set -e
sub=$(git rev-parse --show-toplevel)
super=$(git rev-parse --show-superproject-working-tree)
[ -n "$super" ] || { echo "bump: no superproject; nothing to record"; exit 0; }
[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || { echo "bump: not on main; the pointer follows main"; exit 0; }
sha=$(git rev-parse HEAD)
git fetch -q origin main
[ "$(git rev-parse origin/main)" = "$sha" ] || { echo "bump: origin/main is not at HEAD; push first" >&2; exit 1; }
path=${sub#"$super"/}
short=$(git rev-parse --short=10 "$sha")
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_PREFIX
cd "$super"
if [ "$(git ls-tree HEAD -- "$path" | awk '{print $3}')" != "$sha" ]; then
    tmp=$(mktemp)
    trap 'rm -f "$tmp"' EXIT
    GIT_INDEX_FILE=$tmp git read-tree HEAD
    GIT_INDEX_FILE=$tmp git update-index --cacheinfo 160000,"$sha","$path"
    tree=$(GIT_INDEX_FILE=$tmp git write-tree)
    commit=$(git commit-tree "$tree" -p HEAD -m "Bump BasicModel to $short")
    git update-ref -m "bump: $short" HEAD "$commit"
    git update-index --cacheinfo 160000,"$sha","$path"
    echo "bump: $path recorded at $short in the superproject"
fi
git push
