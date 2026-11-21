"""PX4 DDS topic naming and Offboard activation checks."""
from px4_msgs.msg import VehicleStatus


VEHICLE_STATUS_TOPIC = "/fmu/out/vehicle_status_v4"


def topic(path, msg_type):
    version = getattr(msg_type, "MESSAGE_VERSION", 0)
    return f"/fmu/{path}_v{version}" if version else f"/fmu/{path}"


def armed_offboard(status):
    return (status.arming_state == VehicleStatus.ARMING_STATE_ARMED
            and status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)
