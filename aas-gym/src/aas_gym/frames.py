"""Conversion between the Gazebo world frame and the 2D search-area frame the DQN was trained in."""
import math

LIDAR_MAX_RANGE = 3.5  # m, must match <range><max> of lidar_left/right in x500/model.sdf.erb


def quat_to_yaw(qx, qy, qz, qw):
    """Yaw (rad, 0 = +x, counter-clockwise positive) of a quaternion."""
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


class ArenaFrame:
    """2D arena of width x height metres whose corner (0, 0) sits at (corner_x, corner_y) in the Gazebo world.

    The default puts the 40 x 40 m arena centred on the world origin. Gazebo is ENU (x east, y north, yaw counter-clockwise
    from +x), the same convention as the 2D env, so only a translation is needed.
    """

    def __init__(self, width=40.0, height=40.0, corner_x=-20.0, corner_y=-20.0):
        self.width, self.height = width, height
        self.corner_x, self.corner_y = corner_x, corner_y

    def pose_to_2d(self, pose):
        """pose = [x, y, z, qx, qy, qz, qw] in the Gazebo world -> (x, y, yaw) in the 2D arena."""
        x, y, _z, qx, qy, qz, qw = (float(v) for v in pose)
        return x - self.corner_x, y - self.corner_y, quat_to_yaw(qx, qy, qz, qw)

    def to_gazebo(self, x2d, y2d):
        return x2d + self.corner_x, y2d + self.corner_y


def lidar_range(value, max_range=LIDAR_MAX_RANGE):
    """Range in metres; 'no return' (inf) and 'no scan yet' (NaN) are read as max range (nothing within reach)."""
    v = float(value)
    return max_range if (math.isnan(v) or math.isinf(v) or v > max_range) else max(v, 0.0)


# ---------------------------------------------------------------------------------------------------------------
# YOLO detection -> estimated person position in the 2D arena
# ---------------------------------------------------------------------------------------------------------------
CAMERA_OFFSET_FLU = (0.175, 0.0, -0.05)  # m, camera position in the body frame (x forward, y left, z up), from sensor_config.yaml
PERSON_CENTRE_HEIGHT = 0.9               # m above the ground, where the box centre of a standing person is
MAX_PERSON_RANGE = 8.0                   # m, the 2D env's forward camera range


def _rotate(q, v):
    """Rotate vector v by quaternion q = (qx, qy, qz, qw)."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx, ty, tz = 2.0 * (qy * vz - qz * vy), 2.0 * (qz * vx - qx * vz), 2.0 * (qx * vy - qy * vx)
    return (vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx))


def detection_to_arena(det, frame, person_height=PERSON_CENTRE_HEIGHT, max_range=MAX_PERSON_RANGE,
                       camera_offset=CAMERA_OFFSET_FLU):
    """One detection row (see AASEnv observation "detections") -> (x, y, confidence, range) in the 2D arena, or None.

    The ray through the box centre is intersected with the horizontal plane at the height of a person's centre, using
    the aircraft pose at the time the frame was captured. None if the ray does not point downwards enough to give a
    stable range, or the estimate is beyond max_range.
    """
    _stamp, az_deg, el_deg, _w, score = (float(v) for v in det[:5])
    px, py, pz, qx, qy, qz, qw = (float(v) for v in det[5:12])
    az, el = math.radians(az_deg), math.radians(el_deg)
    q = (qx, qy, qz, qw)
    d_body = (math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el))  # azimuth is positive to the right
    d = _rotate(q, d_body)
    o = _rotate(q, camera_offset)
    cx, cy, cz = px + o[0], py + o[1], pz + o[2]
    if d[2] > -math.sin(math.radians(3.0)):  # needs to look at least ~3 degrees below the horizon
        return None
    t = (person_height - cz) / d[2]
    hx, hy = cx + t * d[0], cy + t * d[1]
    rng = math.hypot(hx - cx, hy - cy)
    if rng > max_range:
        return None
    return hx - frame.corner_x, hy - frame.corner_y, score, rng
