#!/bin/bash
# The SfM datasets -> datasets/ (about 150 GB in total; make datasets/ a symlink to use another disk).   benchmarks/sfm/download.sh [eth3d] [fastmap] [1dsfm]
# The 13 view synthesis scenes are fetched by tools/download_data.py.
set -eo pipefail; cd "$(dirname "$0")/../.."; H=$PWD; mkdir -p datasets
get() { mkdir -p "$(dirname "$2")"; [ -f "$2.ok" ] || { curl -fL --retry 5 -C - -o "$2" "$1"; touch "$2.ok"; }; }
eth3d() {      # undistorted DSLR photos and reference poses; photos are then shrunk to 3200 px
  local d=datasets/eth3d s
  for s in training test; do get https://www.eth3d.net/data/multi_view_${s}_dslr_undistorted.7z $d/$s.7z; 7z x -y -o$d $d/$s.7z > /dev/null; done
  .venv/bin/python tools/shrink_eth3d.py $d datasets/eth3d_small 3200
}
fastmap() {      # Tanks and Temples, Zip-NeRF, Mill-19: photos, COLMAP databases and reference poses published by the authors of FastMap
  local d=datasets/fastmap B=https://huggingface.co/datasets/whc/fastmap_sfm/resolve/main s f
  local tnt="trng_Barn trng_Caterpillar trng_Church trng_Courthouse trng_Ignatius trng_Meetingroom trng_Truck intrmdt_Family intrmdt_Francis intrmdt_Horse intrmdt_Lighthouse intrmdt_M60 intrmdt_Panther intrmdt_Playground intrmdt_Train advn_Auditorium advn_Ballroom advn_Courtroom advn_Museum advn_Palace advn_Temple"
  for s in $(printf 'tnt_%s ' $tnt) z_nyc z_london z_berlin z_alameda mill19_rubble mill19_building; do
    get $B/images/$s.tar $d/images/$s.tar; get $B/databases/$s.db $d/databases/$s.db
    case $s in
      mill19*) get $B/ground_truths/$s.json $d/ground_truths/$s.json ;;
      *) for f in cameras images points3D; do get $B/ground_truths/$s/$f.bin $d/ground_truths/$s/$f.bin; done ;;
    esac
    [ -d $d/img/$s ] || { mkdir -p $d/img/$s; tar xf $d/images/$s.tar -C $d/img/$s --no-same-owner; }
  done
}
1dsfm() {      # internet photo collections
  local d=datasets/1dsfm B=http://landmark.cs.cornell.edu/projects/1dsfm s
  get $B/datasets.tar.gz $d/datasets.tar.gz; mkdir -p $d/gt; tar xf $d/datasets.tar.gz -C $d/gt
  for s in Madrid_Metropolis Alamo; do get $B/images.$s.tar $d/images.$s.tar; mkdir -p $d/raw; tar xf $d/images.$s.tar -C $d/raw; done
}
for s in "${@:-eth3d fastmap 1dsfm}"; do for x in $s; do $x; done; done
