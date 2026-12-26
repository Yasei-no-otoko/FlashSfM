#!/bin/bash
# Fetches external code at the exact versions this project was tested with.
#   setup/third_party.sh                          InstantGS (needed; a git submodule)
#   setup/third_party.sh InstantSfM fastmap ...   methods we compare with
set -e; cd "$(dirname "$0")/.."; mkdir -p third_party
get() {
  [ -d "third_party/$1" ] || git clone -q --recursive "$2" "third_party/$1"
  git -C "third_party/$1" checkout -q "$3"
  git -C "third_party/$1" submodule -q update --init --recursive
  echo "$1 $3"
}
for n in "${@:-InstantGS}"; do
  case $n in
    InstantGS) git submodule update -q --init --recursive third_party/InstantGS; echo "InstantGS $(git -C third_party/InstantGS rev-parse HEAD)" ;;
    InstantSfM) get InstantSfM https://github.com/cre185/InstantSfM d3e599e1a42b4c5a806a84d9f383e1005d25f61b ;;
    fastmap) get fastmap https://github.com/pals-ttic/fastmap dafd165121036746e32a270a0a4e252fafb41ad7 ;;
    gaussian-splatting) get gaussian-splatting https://github.com/graphdeco-inria/gaussian-splatting 54c035f7834b564019656c3e3fcc3646292f727d ;;
    VGGT-Mu) get VGGT-Mu https://github.com/davnords/VGGT-Mu 2d751cfeae4b48b42579ab63f0b91a3092c46676 ;;
    *) echo "unknown: $n"; exit 1 ;;
  esac
done
