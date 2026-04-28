import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/admin/tracking_ws/src/multi_object_tracker/install/multi_object_tracker'
