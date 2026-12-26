# Known intrinsics: keep them fixed, as in the authors' ETH3D script (tools/eval_eth3d_pose_auc.py, skip_view_graph_calibration). Ours, not from the authors.
import copy
from instantsfm.config.colmap import CONFIG as _C
from instantsfm.controllers.config import GENERAL_OPTIONS

GENERAL_OPTIONS["skip_view_graph_calibration"] = True
CONFIG = copy.deepcopy(_C)
CONFIG["BUNDLE_ADJUSTER_OPTIONS"].update(optimize_intrinsics=False)
