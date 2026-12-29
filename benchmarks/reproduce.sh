#!/bin/bash
# The experiments of the paper, in this order. One RTX 4090: about a day, most of it for the compared methods.
# Finished scenes are skipped, so it can be stopped and started again. Run nothing else on the machine meanwhile.
set -e; cd "$(dirname "$0")/.."; P=.venv/bin/python; IG=toolchain/igs/bin/python; V=toolchain/vggtmu/bin/python; N=results/nvs/roots
SFM=benchmarks/sfm/run.py; OURS=benchmarks/sfm/ours.py; MU=benchmarks/sfm/vggt_mu.py; NVS=benchmarks/nvs_baselines
# structure from motion
$P $OURS fastest,fine m360 nvs4 eth3d_known eth3d tnt --rep 5  # optional, more than 1000 photos per scene: zip mill web
$P $SFM glomap,instantsfm,fastmap m360 nvs4 tnt  # optional: zip mill web
# optional, about 3 h: time of features and matching for tnt, whose databases are downloaded
# $P benchmarks/sfm/matching_time.py tnt
$P $SFM glomap,instantsfm,fastmap eth3d_known eth3d --rep 3
$V $MU raw,ref m360 nvs4 eth3d tnt
# view synthesis
$P $NVS/prepare.py glomap fastmap instantsfm vggtmu_ref vggtmu_raw
$P $NVS/train.py instantgs reference=data glomap=$N/glomap instantsfm=$N/instantsfm fastmap=$N/fastmap vggtmu_ref=$N/vggtmu_ref vggtmu_raw=$N/vggtmu_raw --rep 2
# optional, about 4 h, not in the paper: the original 3DGS on the reference poses
# $P $NVS/train.py 3dgs reference=data
$IG benchmarks/end_to_end.py fastest fine
OUT=results/schedule.json REP=2 $IG benchmarks/end_to_end.py .3:100000 .5:100000 .65:100000 1:100000 1.5:100000 .3:0 .5:0 .65:0 1:0 1.5:0
# ablation and stage times
$P benchmarks/ablation.py  # needs tnt
# $P benchmarks/ablation_ratios.py  # optional: needs tnt and zip
# the tables of README.md from results/
$P tools/readme_tables.py
