"""Head pose (yaw/pitch/roll) from MediaPipe's facial transformation matrix.

Requires a ``FaceLandmarkResult.transformation_matrix``, which is only
populated when ``FaceLandmarker`` is created with
``output_transformation_matrixes=True``.

The rotation is decomposed with scipy's ``'xzy'`` extrinsic Euler
convention. This was determined empirically, not assumed: an earlier,
hand-rolled Z-Y-X decomposition turned out to mix pitch and roll together
— live-testing against real head motion showed nodding barely moved its
"pitch" output but swung its "roll" output by 50+ degrees. Comparing all
12 proper Euler conventions (6 axis orders x intrinsic/extrinsic) against
recorded nod and turn motion, ``'xzy'`` extrinsic gave by far the cleanest
separation between the three axes.

Sign conventions, confirmed live against a real face:
- pitch: positive = chin down (looking down), negative = chin up.
- yaw: positive = turning the head to the person's own left, negative =
  their right.
- roll has not been independently validated with a pure-roll motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class HeadPose:
    """Head rotation in degrees; see module docstring for sign conventions."""

    yaw: float
    pitch: float
    roll: float


def estimate_head_pose(transformation_matrix: np.ndarray) -> HeadPose:
    """Decompose a (4, 4) face-to-camera transformation matrix into Euler angles."""
    rotation = np.asarray(transformation_matrix)[:3, :3]
    pitch, roll, yaw = Rotation.from_matrix(rotation).as_euler("xzy", degrees=True)
    return HeadPose(yaw=float(yaw), pitch=float(pitch), roll=float(roll))
