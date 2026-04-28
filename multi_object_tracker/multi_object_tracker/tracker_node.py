#!/usr/bin/env python3
import sys
import os
import threading
import time
import json
from collections import deque
import queue
import psutil
import gc
import concurrent.futures
from scipy.optimize import linear_sum_assignment
import numpy as np

# Add virtual environment path (your custom Python site-packages)
venv_path = '/home/admin/tracking_ws/opencv_env/lib/python3.12/site-packages'
if os.path.exists(venv_path) and venv_path not in sys.path:
    sys.path.insert(0, venv_path)

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, ColorRGBA
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point, PointStamped, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from ultralytics import YOLO
import cv2
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from tf2_ros import TransformBroadcaster


class OptimizedTracker(Node):
    def __init__(self):
        super().__init__('optimized_tracker_node')

        # Declare parameters
        self.declare_parameters('', [
            ('image_topic', '/image'),
            ('model_name', 'yolov8n.pt'),
            ('tracker_type', 'CSRT'),
            ('confidence_threshold', 0.4),
            ('redetection_interval', 30),
            ('camera_frame', 'camera_link'),
            ('world_frame', 'map'),
            ('max_disappeared_frames', 30),
            ('enable_display', False),
            ('min_box_area', 1500),
            ('output_width', 640),
            ('output_height', 480),
            ('tracker_update_interval', 1),
            ('detection_interval', 5),
            ('buffer_size', 10),
            ('max_detection_fps', 5),
            ('max_tracking_fps', 30),
            ('cpu_threshold', 80.0),
            ('mem_threshold', 80.0),
            ('adaptive_mode', True),
            ('frame_skip_threshold', 0.5),
            ('min_tracking_fps', 15),
            ('dynamic_resolution', True),
            ('low_res_width', 320),
            ('low_res_height', 240),
            ('max_trackers', 5),
            ('tracker_replacement_threshold', 0.6),  # New parameter for replacement threshold
            ('detection_confidence_boost', 0.1),     # Boost for new detections vs existing trackers
        ])

        # Load parameters
        self.model_path = self.get_parameter('model_name').value
        self.tracker_type = self.get_parameter('tracker_type').value
        self.detection_confidence_threshold = self.get_parameter('confidence_threshold').value
        self.redetection_interval = self.get_parameter('redetection_interval').value
        self.camera_frame = self.get_parameter('camera_frame').value
        self.world_frame = self.get_parameter('world_frame').value
        self.max_disappeared_frames = self.get_parameter('max_disappeared_frames').value
        self.enable_display = self.get_parameter('enable_display').value
        self.min_box_area = self.get_parameter('min_box_area').value
        self.output_width = self.get_parameter('output_width').value
        self.output_height = self.get_parameter('output_height').value
        self.tracker_update_interval = max(1, self.get_parameter('tracker_update_interval').value)
        self.detection_interval = max(1, self.get_parameter('detection_interval').value)
        self.buffer_size = max(2, int(self.get_parameter('buffer_size').value))
        self.max_detection_fps = self.get_parameter('max_detection_fps').value
        self.max_tracking_fps = self.get_parameter('max_tracking_fps').value
        self.cpu_threshold = self.get_parameter('cpu_threshold').value
        self.mem_threshold = self.get_parameter('mem_threshold').value
        self.adaptive_mode = self.get_parameter('adaptive_mode').value
        self.frame_skip_threshold = self.get_parameter('frame_skip_threshold').value
        self.min_tracking_fps = self.get_parameter('min_tracking_fps').value
        self.dynamic_resolution = self.get_parameter('dynamic_resolution').value
        self.low_res_width = self.get_parameter('low_res_width').value
        self.low_res_height = self.get_parameter('low_res_height').value
        self.max_trackers = self.get_parameter('max_trackers').value
        self.tracker_replacement_threshold = self.get_parameter('tracker_replacement_threshold').value
        self.detection_confidence_boost = self.get_parameter('detection_confidence_boost').value

        try:
            self.model = YOLO(self.model_path)
            self.model.fuse()
            self.get_logger().info(f"Successfully loaded YOLO model on CPU from {self.model_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to load YOLO model: {str(e)}")
            raise

        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)
        self.trackers = []
        self.tracked_objects = {}
        self.next_id = 0
        self.frame_count = 0
        self.initialized = False
        self.last_detection_time = self.get_clock().now()
        self.last_marker_publish_time = self.get_clock().now()
        self.camera_height = 1.5
        self.image_width = None
        self.image_height = None
        self.focal_length = None
        self.last_processed_time = time.time()

        # Enhanced detection management
        self.pending_detections = []  # Store detections for smart replacement
        self.detection_history = deque(maxlen=10)  # Track recent detections
        self.last_replacement_time = time.time()
        self.replacement_cooldown = 0.5  # Minimum time between replacements

        # Queues and timing variables
        self.processing_times = deque(maxlen=30)
        self.detection_processing_times = deque(maxlen=30)
        self.tracking_processing_times = deque(maxlen=30)
        self.system_load_times = deque(maxlen=30)
        self.current_resolution = (self.output_width, self.output_height)
        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
            'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
            'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
            'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
            'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
            'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(len(self.class_names), 3)).tolist()

        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST, depth=1
        )

        # Reduced buffer sizes for lower latency
        self.main_frame_queue = queue.Queue(maxsize=2)  
        self.detection_frame_queue = queue.Queue(maxsize=1)  
        self.stop_threads = threading.Event()
        self.latest_detections = None
        self.detection_ready = threading.Event()
        self.frames_received_count = 0
        self.detection_fps = 0.0
        self.tracking_fps = 0.0
        self.skipped_frames = 0
        self.dropped_frames = 0
        self.last_frame_time = time.time()
        self.frame_rate = 0.0
        self.performance_mode = 'high'
        self.last_resolution_change = time.time()
        self.current_cpu_load = 0.0
        self.current_mem_load = 0.0

        self.peak_cpu = 0
        self.last_peak_reset = time.time()

        # CORRECTED: Renamed the executor for parallel tracker updates to avoid conflict
        self.tracker_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4) 

        self.detection_thread = threading.Thread(target=self.detection_worker, daemon=True)
        self.tracking_thread = threading.Thread(target=self.tracking_worker, daemon=True)
        self.detection_thread.start()
        self.tracking_thread.start()

        topic_name = self.get_parameter('image_topic').value
        self.image_sub = self.create_subscription(Image, topic_name, self.image_callback, self.qos_profile)
        self.get_logger().info(f"Subscribed to {topic_name} BEST_EFFORT QoS")

        self.position_pub = self.create_publisher(String, '/tracked_objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/tracking_markers', 10)
        self.tracked_image_pub = self.create_publisher(Image, '/tracked_image', self.qos_profile)
        self.positions_pub = self.create_publisher(PointStamped, '/object_positions', 10)
        self.performance_pub = self.create_publisher(String, '/tracker_performance', 10)

        self.stats_timer = self.create_timer(2.0, self.print_statistics)
        self.system_monitor_timer = self.create_timer(5.0, self.check_system_load)
        self.get_logger().info('Optimized Multi-Object Tracker Node initialized. Waiting for images...')

    def check_system_load(self):
        try:
            self.current_cpu_load = psutil.cpu_percent(interval=0.5)
            self.current_mem_load = psutil.virtual_memory().percent
            self.system_load_times.append((self.current_cpu_load, self.current_mem_load))
            
            self.adjust_performance() 

            perf_data = {
                'cpu': self.current_cpu_load,
                'memory': self.current_mem_load,
                'tracking_fps': self.tracking_fps,
                'detection_fps': self.detection_fps,
                'skipped_frames': self.skipped_frames,
                'dropped_frames': self.dropped_frames,
                'mode': self.performance_mode,
                'resolution': f"{self.current_resolution[0]}x{self.current_resolution[1]}",
                'active_trackers': len(self.trackers),
                'pending_detections': len(self.pending_detections)
            }
            self.performance_pub.publish(String(data=json.dumps(perf_data)))
        except Exception as e:
            self.get_logger().error(f"Error monitoring system load: {str(e)}")

    def adjust_performance(self):
        """Enhanced mode switching using both CPU and FPS"""
        if not self.adaptive_mode:
            return
        
        current_cpu = psutil.cpu_percent(interval=0.05)
        self.peak_cpu = max(self.peak_cpu, current_cpu)
        
        if time.time() - self.last_peak_reset > 1.0:
            self.peak_cpu = 0
            self.last_peak_reset = time.time()

        fps_ok = self.tracking_fps >= self.min_tracking_fps
        cpu_ok = self.peak_cpu < self.cpu_threshold
        mem_ok = self.current_mem_load < self.mem_threshold

        if not (fps_ok and cpu_ok and mem_ok):
            self._degrade_mode()
        elif fps_ok and cpu_ok and mem_ok: 
            self._improve_mode()

    def _degrade_mode(self):
        """Step down performance mode"""
        new_mode = self.performance_mode
        new_res = self.current_resolution
        new_max_detection_fps = self.max_detection_fps

        if self.performance_mode == 'high':
            new_mode = 'medium'
            new_res = (self.output_width // 2, self.output_height // 2)
            new_max_detection_fps = 3
        elif self.performance_mode == 'medium':
            new_mode = 'low'
            new_res = (self.low_res_width, self.low_res_height)
            new_max_detection_fps = 2  # Keep detection running even in low mode

        if new_mode != self.performance_mode or new_res != self.current_resolution:
            self.performance_mode = new_mode
            self.current_resolution = new_res
            self.max_detection_fps = new_max_detection_fps
            self.get_logger().info(f"Degraded to {new_mode} mode with resolution {new_res[0]}x{new_res[1]}, Detection FPS: {self.max_detection_fps}")

    def _improve_mode(self):
        """Step up performance mode"""
        new_mode = self.performance_mode
        new_res = self.current_resolution
        new_max_detection_fps = self.max_detection_fps

        if self.performance_mode == 'low':
            new_mode = 'medium'
            new_res = (self.output_width // 2, self.output_height // 2)
            new_max_detection_fps = 3
        elif self.performance_mode == 'medium':
            new_mode = 'high'
            new_res = (self.output_width, self.output_height)
            new_max_detection_fps = 5

        if new_mode != self.performance_mode or new_res != self.current_resolution:
            self.performance_mode = new_mode
            self.current_resolution = new_res
            self.max_detection_fps = new_max_detection_fps
            self.get_logger().info(f"Improved to {new_mode} mode with resolution {new_res[0]}x{new_res[1]}, Detection FPS: {self.max_detection_fps}")

    def print_statistics(self):
        main_buffer_size = self.main_frame_queue.qsize()
        detection_buffer_size = self.detection_frame_queue.qsize()
        self.get_logger().info(
            f"Performance Stats:\n"
            f"  Frames received: {self.frames_received_count}\n"
            f"  Main buffer: {main_buffer_size}/2\n"
            f"  Detection buffer: {detection_buffer_size}/1\n"
            f"  Tracking FPS: {self.tracking_fps:.1f} (target: {self.max_tracking_fps})\n"
            f"  Detection FPS: {self.detection_fps:.1f} (target: {self.max_detection_fps})\n"
            f"  Skipped frames: {self.skipped_frames}\n"
            f"  Dropped frames: {self.dropped_frames}\n"
            f"  CPU: {self.current_cpu_load:.1f}% (Peak: {self.peak_cpu:.1f}%), Mem: {self.current_mem_load:.1f}%\n"
            f"  Mode: {self.performance_mode}, Resolution: {self.current_resolution[0]}x{self.current_resolution[1]}\n"
            f"  Trackers: {len(self.trackers)}/{self.max_trackers}, Objects: {len(self.tracked_objects)}\n"
            f"  Pending detections: {len(self.pending_detections)}"
        )

    def create_tracker(self):
        """Adaptive tracker creation based on load and performance mode"""
        try:
            if (self.performance_mode != 'high' or
                self.current_cpu_load > 50 or
                len(self.trackers) >= self.max_trackers):
                return cv2.legacy.TrackerKCF_create()
            else:
                return cv2.legacy.TrackerCSRT_create()
        except Exception as e:
            self.get_logger().error(f"Could not create tracker: {e}. Falling back to KCF.")
            return cv2.legacy.TrackerKCF_create()

    def calculate_iou(self, box1, box2):
        """Improved IoU calculation with better handling"""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Calculate intersection coordinates
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)  # Fixed: was using h1 instead of h2
        
        # No intersection case
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
            
        # Calculate areas
        intersection = (xi2 - xi1) * (yi2 - yi1)
        union = w1 * h1 + w2 * h2 - intersection
        
        return intersection / union if union > 0 else 0.0

    def calculate_distance_between_boxes(self, box1, box2):
        """Calculate center-to-center distance between two boxes"""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        center1_x, center1_y = x1 + w1/2, y1 + h1/2
        center2_x, center2_y = x2 + w2/2, y2 + h2/2
        
        return np.sqrt((center1_x - center2_x)**2 + (center1_y - center2_y)**2)

    def is_bbox_in_frame(self, bbox, frame_width, frame_height, margin=5):
        """More strict check if bounding box is within frame boundaries"""
        x, y, w, h = bbox
        
        # Check if box is completely outside frame
        if x + w <= margin or y + h <= margin or x >= frame_width - margin or y >= frame_height - margin:
            return False
            
        # Check if box has reasonable overlap with frame
        overlap_x1 = max(0, x)
        overlap_y1 = max(0, y)
        overlap_x2 = min(frame_width, x + w)
        overlap_y2 = min(frame_height, y + h)
        
        if overlap_x2 <= overlap_x1 or overlap_y2 <= overlap_y1:
            return False
            
        overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
        bbox_area = w * h
        
        # Require at least 50% overlap to be considered "in frame"
        return overlap_area / max(bbox_area, 1) >= 0.5

    def is_bbox_mostly_out_of_frame(self, bbox, frame_width, frame_height):
        """Enhanced out-of-frame detection with stricter thresholds"""
        x, y, w, h = bbox
        
        # Calculate overlap with frame
        overlap_x1 = max(0, x)
        overlap_y1 = max(0, y)
        overlap_x2 = min(frame_width, x + w)
        overlap_y2 = min(frame_height, y + h)
        
        # No overlap at all
        if overlap_x2 <= overlap_x1 or overlap_y2 <= overlap_y1:
            return True
            
        overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
        bbox_area = w * h
        
        overlap_ratio = overlap_area / max(bbox_area, 1)
        
        # More aggressive removal: if less than 40% of box is visible
        return overlap_ratio < 0.4

    def validate_bbox(self, bbox, frame_width, frame_height):
        """Comprehensive bounding box validation"""
        if bbox is None:
            return False
            
        x, y, w, h = bbox
        
        # Check for invalid dimensions
        if w <= 10 or h <= 10 or w * h < self.min_box_area // 3:
            return False
            
        # Check for reasonable aspect ratio (not too thin/wide)
        aspect_ratio = w / max(h, 1)
        if aspect_ratio > 5 or aspect_ratio < 0.2:
            return False
            
        # Check if mostly in frame
        if not self.is_bbox_in_frame(bbox, frame_width, frame_height):
            return False
            
        return True

    def calculate_tracker_quality_score(self, obj_id, obj_info):
        """Calculate a quality score for a tracker to determine replacement priority"""
        current_time = time.time()
        
        # Base score starts with confidence
        score = obj_info['confidence']
        
        # Penalize for failures
        failure_penalty = (obj_info['consecutive_failures'] * 0.2 + 
                          obj_info['failed_updates'] * 0.1 + 
                          obj_info['out_of_frame_count'] * 0.15)
        
        # Penalize for age (older trackers are more likely to drift)
        age_penalty = min(0.3, (current_time - obj_info.get('creation_time', current_time)) / 10.0)
        
        # Penalize for not being seen recently
        staleness_penalty = min(0.4, (current_time - obj_info['last_seen']) * 2.0)
        
        final_score = max(0.0, score - failure_penalty - age_penalty - staleness_penalty)
        
        return final_score

    def find_worst_tracker_for_replacement(self):
        """Find the worst performing tracker for replacement"""
        if not self.tracked_objects:
            return None
            
        worst_id = None
        worst_score = float('inf')
        
        for obj_id, obj_info in self.tracked_objects.items():
            score = self.calculate_tracker_quality_score(obj_id, obj_info)
            if score < worst_score:
                worst_score = score
                worst_id = obj_id
                
        return worst_id if worst_score < self.tracker_replacement_threshold else None

    def smart_replace_tracker(self, detection, image):
        """Intelligently replace the worst performing tracker with a new detection"""
        current_time = time.time()
        
        # Check replacement cooldown
        if current_time - self.last_replacement_time < self.replacement_cooldown:
            return False
            
        worst_tracker_id = self.find_worst_tracker_for_replacement()
        if worst_tracker_id is None:
            return False
            
        # Create new tracker
        new_tracker = self.create_tracker()
        if new_tracker is None:
            return False
            
        try:
            success = new_tracker.init(image, detection['bbox'])
            if not success:
                return False
                
            # Replace the worst tracker
            old_tracker_index = self.tracked_objects[worst_tracker_id]['tracker_index']
            if old_tracker_index < len(self.trackers):
                self.trackers[old_tracker_index] = new_tracker
                
                # Update tracked object info
                self.tracked_objects[worst_tracker_id].update({
                    'class_name': detection['class_name'],
                    'class_id': detection['class_id'],
                    'confidence': detection['confidence'] + self.detection_confidence_boost,
                    'bbox': detection['bbox'],
                    'failed_updates': 0,
                    'consecutive_failures': 0,
                    'out_of_frame_count': 0,
                    'last_seen': current_time,
                    'creation_time': current_time
                })
                
                self.last_replacement_time = current_time
                self.get_logger().info(f"Replaced tracker {worst_tracker_id} with new {detection['class_name']} detection")
                return True
                
        except Exception as e:
            self.get_logger().error(f"Failed to replace tracker: {str(e)}")
            
        return False

    def pixel_to_world(self, x, y, bbox_height):
        if self.image_width is None or self.image_height is None or self.focal_length is None:
            return 0.0, 0.0, 0.0
        x_centered = x - self.image_width / 2
        y_centered = self.image_height / 2 - y
        distance = max(1.0, self.camera_height * self.focal_length / max(bbox_height, 1))
        world_x = distance * x_centered / self.focal_length
        world_y = distance
        world_z = 0.0
        return world_x, world_y, world_z

    def broadcast_camera_transform(self):
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = self.world_frame
        transform.child_frame_id = self.camera_frame
        transform.transform.translation.z = self.camera_height
        transform.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(transform)

    def create_marker(self, obj_id, obj_info, world_pos):
        marker = Marker()
        marker.header.frame_id = self.world_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "objects"
        marker.id = obj_id
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position = Point(x=world_pos[0], y=world_pos[1], z=world_pos[2])
        marker.pose.orientation.w = 1.0
        x, y, w, h = obj_info['bbox']
        marker.scale.x = max(0.2, w / 100.0)
        marker.scale.y = 0.2
        marker.scale.z = max(0.3, h / 100.0)
        color = self.colors[obj_info['class_id'] % len(self.colors)]
        marker.color = ColorRGBA(r=color[2]/255.0, g=color[1]/255.0, b=color[0]/255.0, a=0.8)
        marker.lifetime.sec = 1
        return marker

    def create_text_marker(self, obj_id, obj_info, world_pos):
        marker = Marker()
        marker.header.frame_id = self.world_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "labels"
        marker.id = obj_id + 1000
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD
        marker.pose.position = Point(x=world_pos[0], y=world_pos[1], z=world_pos[2] + 0.5)
        marker.pose.orientation.w = 1.0
        marker.scale.z = 0.3
        marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        marker.text = f"{obj_info['class_name']} (ID:{obj_id})"
        marker.lifetime.sec = 1
        return marker

    def publish_rviz_markers(self, tracked_info):
        current_time = self.get_clock().now()
        if (current_time - self.last_marker_publish_time).nanoseconds / 1e9 < 0.5:
            return
        self.last_marker_publish_time = current_time
        marker_array = MarkerArray()
        self.broadcast_camera_transform()
        for info in tracked_info:
            obj_id = info['id']
            if obj_id in self.tracked_objects:
                obj_info = self.tracked_objects[obj_id]
                x, y, w, h = obj_info['bbox']
                center_x, center_y = x + w//2, y + h//2
                world_pos = self.pixel_to_world(center_x, center_y, h)
                marker_array.markers.append(self.create_marker(obj_id, obj_info, world_pos))
                marker_array.markers.append(self.create_text_marker(obj_id, obj_info, world_pos))
                pos_msg = PointStamped()
                pos_msg.header.frame_id = self.world_frame
                pos_msg.header.stamp = self.get_clock().now().to_msg()
                pos_msg.point = Point(x=world_pos[0], y=world_pos[1], z=world_pos[2])
                self.positions_pub.publish(pos_msg)
        self.marker_pub.publish(marker_array)

    def detection_worker(self):
        self.get_logger().info("Detection worker started (CPU ONLY) - CONTINUOUS MODE")
        last_detection_time = 0

        while not self.stop_threads.is_set():
            try:
                current_time = time.time()
                detection_interval = max(0.1, 1.0 / self.max_detection_fps)  # Reduced minimum interval

                # Continue detection even under load, just reduce frequency
                if self.adaptive_mode and (self.current_cpu_load > self.cpu_threshold or
                                          self.current_mem_load > self.mem_threshold):
                    detection_interval *= 1.5  # Slower but still running
                    
                if current_time - last_detection_time < detection_interval:
                    time.sleep(0.01)
                    continue
                    
                try:
                    frame = self.detection_frame_queue.get_nowait()
                except queue.Empty:
                    time.sleep(0.01)
                    continue
                    
                if self.dynamic_resolution and self.performance_mode != 'high':
                    frame = cv2.resize(frame, self.current_resolution, interpolation=cv2.INTER_LINEAR)
                    
                start_time = time.time()
                try:
                    results = self.model(frame, verbose=False, imgsz=self.current_resolution[0],
                                        conf=self.detection_confidence_threshold,
                                        iou=0.4,
                                        agnostic_nms=True)
                    if len(results) > 0:
                        self.latest_detections = results[0].boxes
                        self.latest_detection_time = current_time
                        
                        # Store detections for potential use
                        new_detections = []
                        for det in results[0].boxes:
                            if det.conf >= self.detection_confidence_threshold:
                                x1, y1, x2, y2 = map(int, det.xyxy[0])
                                w, h = x2 - x1, y2 - y1
                                bbox = (x1, y1, w, h)
                                
                                if self.validate_bbox(bbox, frame.shape[1], frame.shape[0]):
                                    class_id = int(det.cls[0])
                                    class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
                                    
                                    new_detections.append({
                                        'bbox': bbox,
                                        'class_id': class_id,
                                        'class_name': class_name,
                                        'confidence': float(det.conf[0]),
                                        'timestamp': current_time
                                    })
                        
                        # Update pending detections (keep recent ones)
                        self.pending_detections = [d for d in self.pending_detections 
                                                 if current_time - d['timestamp'] < 1.0]
                        self.pending_detections.extend(new_detections)
                        
                        # Keep only the best detections to avoid memory issues
                        if len(self.pending_detections) > 20:
                            self.pending_detections.sort(key=lambda x: x['confidence'], reverse=True)
                            self.pending_detections = self.pending_detections[:15]
                        
                        if not self.detection_ready.is_set():
                            self.detection_ready.set()
                            self.get_logger().info("First detection completed - Continuous mode active")
                            
                    dt = time.time() - start_time
                    self.detection_fps = 0.9 * self.detection_fps + 0.1 * (1.0 / max(0.001, dt))
                    self.detection_processing_times.append(dt)
                    
                except Exception as e:
                    self.get_logger().error(f"Detection error: {str(e)}")
                    
                last_detection_time = current_time
                
            except Exception as e:
                self.get_logger().error(f"Detection worker error: {str(e)}")
                time.sleep(0.1)

    def update_trackers_parallel(self, frame):
        """Parallel tracker updates with improved error handling"""
        tracker_to_obj_id_map = {}
        for obj_id, obj_info in self.tracked_objects.items():
            if obj_info['tracker_index'] < len(self.trackers) and self.trackers[obj_info['tracker_index']] is not None:
                tracker_to_obj_id_map[self.trackers[obj_info['tracker_index']]] = obj_id

        active_trackers_to_update = self.trackers[:self.max_trackers]
        
        futures = {self.tracker_executor.submit(lambda t, f: t.update(f), t, frame): t for t in active_trackers_to_update}
        
        updated_boxes_and_success = []
        for future in concurrent.futures.as_completed(futures):
            tracker_obj = futures[future]
            try:
                success, box = future.result(timeout=0.1)  # Add timeout
                obj_id = tracker_to_obj_id_map.get(tracker_obj)
                if obj_id is not None:
                    updated_boxes_and_success.append((success, box, obj_id, tracker_obj))
                else:
                    self.get_logger().debug(f"Tracker object not found in map, likely already pruned.")
            except Exception as e:
                self.get_logger().error(f"Parallel tracker update failed: {e}")

        return updated_boxes_and_success

    def associate_detections_to_trackers(self, detections, current_tracker_boxes):
        """Improved association using Hungarian algorithm"""
        if len(detections) == 0 or len(current_tracker_boxes) == 0:
            return [], list(range(len(detections))), list(range(len(current_tracker_boxes)))

        # Create cost matrix based on IoU and distance
        cost_matrix = np.zeros((len(detections), len(current_tracker_boxes)))
        
        for d, detection in enumerate(detections):
            det_bbox = detection['bbox']
            for t, tracker_bbox in enumerate(current_tracker_boxes):
                if tracker_bbox is None:
                    cost_matrix[d, t] = 1.0
                    continue
                    
                iou = self.calculate_iou(det_bbox, tracker_bbox)
                distance = self.calculate_distance_between_boxes(det_bbox, tracker_bbox)
                
                # Normalize distance by frame diagonal
                frame_diagonal = np.sqrt(self.image_width**2 + self.image_height**2)
                normalized_distance = distance / frame_diagonal
                
                # Combined cost: lower is better
                # High IoU and low distance = low cost
                cost = 1.0 - iou + normalized_distance * 0.5
                cost_matrix[d, t] = cost

        # Use Hungarian algorithm for optimal assignment
        try:
            detection_indices, tracker_indices = linear_sum_assignment(cost_matrix)
            
            matched_pairs = []
            unmatched_detections = set(range(len(detections)))
            unmatched_trackers = set(range(len(current_tracker_boxes)))
            
            for d_idx, t_idx in zip(detection_indices, tracker_indices):
                # Only accept matches with reasonable cost
                if cost_matrix[d_idx, t_idx] < 0.8:  # Stricter threshold
                    matched_pairs.append((d_idx, t_idx))
                    unmatched_detections.discard(d_idx)
                    unmatched_trackers.discard(t_idx)
                    
            return matched_pairs, list(unmatched_detections), list(unmatched_trackers)
            
        except Exception as e:
            self.get_logger().error(f"Hungarian algorithm failed: {e}")
            # Fallback to simple greedy matching
            return self._greedy_matching(detections, current_tracker_boxes)

    def _greedy_matching(self, detections, current_tracker_boxes):
        """Fallback greedy matching algorithm"""
        matched_pairs = []
        unmatched_detections = list(range(len(detections)))
        unmatched_trackers = list(range(len(current_tracker_boxes)))
        
        for d_idx, detection in enumerate(detections):
            if d_idx not in unmatched_detections:
                continue
                
            best_match = None
            best_iou = 0.3  # Minimum IoU threshold
            
            for t_idx in unmatched_trackers:
                if current_tracker_boxes[t_idx] is None:
                    continue
                    
                iou = self.calculate_iou(detection['bbox'], current_tracker_boxes[t_idx])
                if iou > best_iou:
                    best_iou = iou
                    best_match = t_idx
            
            if best_match is not None:
                matched_pairs.append((d_idx, best_match))
                unmatched_detections.remove(d_idx)
                unmatched_trackers.remove(best_match)
        
        return matched_pairs, unmatched_detections, unmatched_trackers

    def tracking_worker(self):
        self.get_logger().info("Tracking worker started")
        last_tracking_time = 0

        while not self.stop_threads.is_set():
            try:
                current_time = time.time()
                tracking_interval = 1.0 / self.max_tracking_fps

                if self.adaptive_mode and (self.current_cpu_load > self.cpu_threshold or
                                         self.current_mem_load > self.mem_threshold):
                    time.sleep(0.1)
                    continue
                if current_time - last_tracking_time < tracking_interval:
                    time.sleep(0.01)
                    continue
                try:
                    frame = self.main_frame_queue.get_nowait()
                except queue.Empty:
                    time.sleep(0.01)
                    continue
                while self.main_frame_queue.qsize() > 0:
                    try:
                        frame = self.main_frame_queue.get_nowait()
                        self.skipped_frames += 1
                    except queue.Empty:
                        break
                start_time = time.time()
                self.process_frame(frame)
                dt = time.time() - start_time
                self.tracking_processing_times.append(dt)
                self.tracking_fps = 0.9 * self.tracking_fps + 0.1 * (1.0 / max(0.001, dt))
                last_tracking_time = current_time
            except Exception as e:
                self.get_logger().error(f"Tracking worker error: {str(e)}")
                time.sleep(0.1)

    def initialize_trackers(self, image):
        self.image_height, self.image_width = image.shape[:2]
        self.focal_length = self.image_width / (2 * np.tan(np.pi / 6))
        if not self.detection_ready.wait(timeout=5.0):
            self.get_logger().warn("No detections available for initialization")
            self.initialized = True
            return
        detections = self.latest_detections
        if detections is None or len(detections) == 0:
            self.get_logger().info("No objects detected in first frame")
            self.initialized = True
            return
        self.trackers = []
        self.tracked_objects = {}
        self.next_id = 0
        successful_inits = 0
        current_time = time.time()
        
        detections_sorted = sorted([det for det in detections if det.conf >= self.detection_confidence_threshold], key=lambda x: x.conf, reverse=True)

        for i, det in enumerate(detections_sorted):
            if len(self.trackers) >= self.max_trackers:
                self.get_logger().info(f"Reached max_trackers ({self.max_trackers}) during initialization. Skipping remaining detections.")
                break

            x1, y1, x2, y2 = map(int, det.xyxy[0])
            w, h = x2 - x1, y2 - y1
            bbox = (x1, y1, w, h)
            
            if not self.validate_bbox(bbox, self.image_width, self.image_height):
                continue
                
            class_id = int(det.cls[0])
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
            tracker = self.create_tracker()
            if tracker is not None:
                try:
                    success = tracker.init(image, bbox)
                    if success:
                        self.trackers.append(tracker)
                        current_tracker_index = len(self.trackers) - 1
                        self.tracked_objects[self.next_id] = {
                            'class_name': class_name,
                            'class_id': class_id,
                            'confidence': float(det.conf[0]),
                            'bbox': bbox,
                            'failed_updates': 0,
                            'last_seen': current_time,
                            'out_of_frame_count': 0,
                            'tracker_index': current_tracker_index,
                            'consecutive_failures': 0,
                            'creation_time': current_time
                        }
                        self.next_id += 1
                        successful_inits += 1
                except Exception as e:
                    self.get_logger().error(f"Tracker initialization error: {str(e)}")
        self.get_logger().info(f'Initialized {successful_inits} trackers - Continuous detection active')
        self.initialized = True
        self.last_detection_time = self.get_clock().now()

    def update_trackers_with_detection(self, image):
        """Enhanced tracker-detection association with continuous replacement capability"""
        # Always try to use fresh detections first
        if not self.detection_ready.is_set() or self.latest_detections is None:
            # If no fresh detections, try to use pending ones for replacement
            if self.pending_detections:
                self.process_pending_detections_for_replacement(image)
            return

        detections = self.latest_detections
        
        # Get current tracker boxes
        current_boxes_and_results = self.update_trackers_parallel(image)
        current_boxes = []
        valid_tracker_indices = []
        
        for success, box, obj_id, tracker_obj in current_boxes_and_results:
            if success and self.validate_bbox(box, self.image_width, self.image_height):
                current_boxes.append(box)
                valid_tracker_indices.append(obj_id)
            else:
                current_boxes.append(None)
                valid_tracker_indices.append(obj_id)

        # Prepare detection data
        new_detections = []
        detections_sorted = sorted([det for det in detections if det.conf >= self.detection_confidence_threshold], 
                                 key=lambda x: x.conf, reverse=True)

        for det in detections_sorted:
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            w, h = x2 - x1, y2 - y1
            bbox = (x1, y1, w, h)
            
            if not self.validate_bbox(bbox, self.image_width, self.image_height):
                continue
                
            class_id = int(det.cls[0])
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
            
            new_detections.append({
                'bbox': bbox,
                'class_id': class_id,
                'class_name': class_name,
                'confidence': float(det.conf[0])
            })

        # Associate detections to trackers
        if new_detections and current_boxes:
            matched_pairs, unmatched_detections, unmatched_trackers = self.associate_detections_to_trackers(
                new_detections, current_boxes)
            
            # Update matched trackers with better detection boxes
            for det_idx, track_idx in matched_pairs:
                if track_idx < len(valid_tracker_indices):
                    obj_id = valid_tracker_indices[track_idx]
                    if obj_id in self.tracked_objects:
                        detection = new_detections[det_idx]
                        # Reinitialize tracker with better detection
                        try:
                            tracker_index = self.tracked_objects[obj_id]['tracker_index']
                            if tracker_index < len(self.trackers):
                                new_tracker = self.create_tracker()
                                if new_tracker.init(image, detection['bbox']):
                                    self.trackers[tracker_index] = new_tracker
                                    self.tracked_objects[obj_id]['bbox'] = detection['bbox']
                                    self.tracked_objects[obj_id]['confidence'] = detection['confidence']
                                    self.tracked_objects[obj_id]['consecutive_failures'] = 0
                                    self.tracked_objects[obj_id]['last_seen'] = time.time()
                                    self.get_logger().debug(f"Reinitialized tracker {obj_id} with detection")
                        except Exception as e:
                            self.get_logger().error(f"Failed to reinitialize tracker: {e}")
        else:
            unmatched_detections = list(range(len(new_detections)))

        # Handle unmatched detections with smart replacement
        for det_idx in unmatched_detections:
            detection = new_detections[det_idx]
            
            # First try to add new tracker if under limit
            if len(self.trackers) < self.max_trackers:
                self.add_new_tracker(detection, image)
            else:
                # Try smart replacement
                if self.smart_replace_tracker(detection, image):
                    self.get_logger().debug(f"Replaced tracker with {detection['class_name']}")

    def process_pending_detections_for_replacement(self, image):
        """Process pending detections to potentially replace poor trackers"""
        if not self.pending_detections:
            return
            
        # Sort pending detections by confidence
        sorted_pending = sorted(self.pending_detections, key=lambda x: x['confidence'], reverse=True)
        
        # Try to replace poor trackers with high-confidence pending detections
        for detection in sorted_pending[:3]:  # Try top 3 pending detections
            if self.smart_replace_tracker(detection, image):
                self.get_logger().debug(f"Replaced tracker with pending {detection['class_name']} detection")
                break

    def add_new_tracker(self, detection, image):
        """Add a new tracker for a detection"""
        tracker = self.create_tracker()
        if tracker is not None:
            try:
                success = tracker.init(image, detection['bbox'])
                if success:
                    current_time = time.time()
                    self.trackers.append(tracker)
                    current_tracker_index = len(self.trackers) - 1
                    self.tracked_objects[self.next_id] = {
                        'class_name': detection['class_name'],
                        'class_id': detection['class_id'],
                        'confidence': detection['confidence'],
                        'bbox': detection['bbox'],
                        'failed_updates': 0,
                        'last_seen': current_time,
                        'out_of_frame_count': 0,
                        'tracker_index': current_tracker_index,
                        'consecutive_failures': 0,
                        'creation_time': current_time
                    }
                    self.next_id += 1
                    self.get_logger().info(f"Added new tracker for {detection['class_name']} (ID: {self.next_id - 1})")
                    return True
            except Exception as e:
                self.get_logger().error(f"Failed to add new tracker: {str(e)}")
        return False

    def process_frame(self, frame):
        start_time = time.time()
        if not self.initialized:
            self.initialize_trackers(frame)
            return
        
        # Always try detection updates - no tracker limit blocking
        if self.frame_count % self.detection_interval == 0:
            self.update_trackers_with_detection(frame)

        frame_h, frame_w = frame.shape[:2]
        
        valid_trackers = []
        tracked_info = []
        ids_to_keep = set()
        
        # Use parallel tracker updates
        updated_tracker_results = self.update_trackers_parallel(frame)
        current_obj_data = {k: v for k, v in self.tracked_objects.items()}

        for success, box, obj_id, tracker_obj in updated_tracker_results:
            obj_info = current_obj_data.get(obj_id)
            
            if obj_info is None:
                continue

            if success and box is not None:
                x, y, w, h = map(int, box)
                bbox = (x, y, w, h)

                # Enhanced validation with stricter out-of-frame detection
                if self.is_bbox_mostly_out_of_frame(bbox, frame_w, frame_h):
                    obj_info['out_of_frame_count'] += 1
                    self.get_logger().debug(f"Object ID {obj_id} out of frame (count: {obj_info['out_of_frame_count']})")
                    
                    # Remove immediately if mostly out of frame
                    if obj_info['out_of_frame_count'] >= 2:  # More aggressive removal
                        self.get_logger().debug(f"Removing object ID {obj_id} - persistently out of frame")
                        continue
                
                # Additional bbox validation
                if not self.validate_bbox(bbox, frame_w, frame_h):
                    obj_info['consecutive_failures'] += 1
                    if obj_info['consecutive_failures'] >= 3:  # Remove after 3 consecutive failures
                        self.get_logger().debug(f"Removing object ID {obj_id} - invalid bbox")
                        continue
                else:
                    # Valid update
                    obj_info['bbox'] = bbox
                    obj_info['failed_updates'] = 0
                    obj_info['consecutive_failures'] = 0
                    obj_info['last_seen'] = time.time()
                    obj_info['out_of_frame_count'] = 0
                    
                    valid_trackers.append(tracker_obj)
                    obj_info['tracker_index'] = len(valid_trackers) - 1
                    ids_to_keep.add(obj_id)
                    
                    color = self.colors[obj_info['class_id'] % len(self.colors)]
                    
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    label = f"{obj_info['class_name']} ID:{obj_id}"
                    cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    
                    tracked_info.append({
                        'id': obj_id,
                        'class_name': obj_info['class_name'],
                        'confidence': obj_info['confidence'],
                        'bbox': {'x': x, 'y': y, 'width': w, 'height': h}
                    })
            else:
                # Tracker update failed
                obj_info['consecutive_failures'] += 1
                obj_info['failed_updates'] += 1
                
                # More aggressive removal for failed trackers
                if obj_info['consecutive_failures'] >= 2 or obj_info['failed_updates'] >= 3:
                    self.get_logger().debug(f"Removing object ID {obj_id} - tracker update failed persistently")
                    continue

        # Update self.trackers and self.tracked_objects
        self.trackers = valid_trackers
        
        # More aggressive cleanup - remove objects not seen recently
        current_time = time.time()
        self.tracked_objects = {
            k: self.tracked_objects[k] for k in ids_to_keep 
            if current_time - self.tracked_objects[k]['last_seen'] < 0.5  # Reduced from 1.0 to 0.5 seconds
        }

        if tracked_info:
            self.position_pub.publish(String(data=json.dumps(tracked_info)))
            self.publish_rviz_markers(tracked_info)

        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        avg_time = sum(self.processing_times) / len(self.processing_times)
        fps = 1.0 / avg_time if avg_time > 0 else 0
        
        info_text = f"FPS: {fps:.1f} | Objs: {len(tracked_info)} | {self.tracker_type} | {self.performance_mode} | CONTINUOUS"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        try:
            tracked_image_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            tracked_image_msg.header.frame_id = self.camera_frame
            self.tracked_image_pub.publish(tracked_image_msg)
        except Exception as e:
            self.get_logger().error(f"Failed to publish tracked image: {str(e)}")

        if self.enable_display:
            cv2.imshow("Optimized Tracker - Continuous Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.stop_threads.set()

        self.frame_count += 1

    def _prune_trackers(self):
        """Enhanced pruning with better selection criteria - rarely needed now due to continuous replacement"""
        if len(self.tracked_objects) <= self.max_trackers:
            return

        # Sort objects by multiple criteria: failures, last seen time, confidence
        sorted_objects = sorted(
            self.tracked_objects.items(),
            key=lambda item: (
                item[1]['consecutive_failures'],  # Higher failures = more likely to remove
                item[1]['failed_updates'],
                -item[1]['last_seen'],  # Older objects = more likely to remove  
                -item[1]['confidence']  # Lower confidence = more likely to remove
            ),
            reverse=True  # Worst objects first
        )

        num_to_prune = len(self.tracked_objects) - self.max_trackers
        ids_to_keep_after_prune = {obj_id for obj_id, _ in sorted_objects[num_to_prune:]}

        # Build new data structures
        new_tracked_objects = {
            obj_id: self.tracked_objects[obj_id]
            for obj_id in ids_to_keep_after_prune
        }

        new_trackers_list = []
        for obj_id, obj_info in new_tracked_objects.items():
            if obj_info['tracker_index'] < len(self.trackers):
                old_tracker = self.trackers[obj_info['tracker_index']]
                new_trackers_list.append(old_tracker)
                obj_info['tracker_index'] = len(new_trackers_list) - 1

        self.tracked_objects = new_tracked_objects
        self.trackers = new_trackers_list
        self.get_logger().info(f"Emergency pruning - Now tracking {len(self.trackers)} objects.")

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8') 
            if self.dynamic_resolution and self.performance_mode != 'high':
                frame = cv2.resize(frame, self.current_resolution, interpolation=cv2.INTER_LINEAR)
            
            current_time = time.time()
            if hasattr(self, 'last_frame_time'):
                dt = current_time - self.last_frame_time
                if dt > 0:
                    self.frame_rate = 0.9 * self.frame_rate + 0.1 * (1.0 / dt)
            self.last_frame_time = current_time
            self.frames_received_count += 1

            try:
                while not self.main_frame_queue.empty():
                    try:
                        self.main_frame_queue.get_nowait()
                        self.dropped_frames += 1
                    except queue.Empty:
                        break
                self.main_frame_queue.put_nowait(frame.copy())
            except queue.Full:
                pass

            # Continue feeding detection queue regardless of tracker count
            if self.max_detection_fps > 0 and self.frame_rate > 0:
                detection_frame_interval = max(1, int(self.frame_rate / self.max_detection_fps))
                if self.frames_received_count % detection_frame_interval == 0:
                    try:
                        while not self.detection_frame_queue.empty():
                            try:
                                self.detection_frame_queue.get_nowait()
                            except queue.Empty:
                                break
                        self.detection_frame_queue.put_nowait(frame.copy())
                    except queue.Full:
                        pass
                    
            if self.frames_received_count == 1:
                self.get_logger().info("First frame received - Continuous detection starting!")
        except Exception as e:
            self.get_logger().error(f"Error in image callback: {str(e)}")

    def shutdown(self):
        self.get_logger().info("Initiating shutdown...")
        self.stop_threads.set()
        if self.detection_thread.is_alive():
            self.detection_thread.join(timeout=2.0)
        if self.tracking_thread.is_alive():
            self.tracking_thread.join(timeout=2.0)
        
        # Shutdown the ThreadPoolExecutor for trackers
        self.tracker_executor.shutdown(wait=True) 

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        while not self.main_frame_queue.empty():
            try:
                self.main_frame_queue.get_nowait()
            except queue.Empty:
                break
        while not self.detection_frame_queue.empty():
            try:
                self.detection_frame_queue.get_nowait()
            except queue.Empty:
                break
        gc.collect()
        self.get_logger().info("Shutdown complete")


def main(args=None):
    rclpy.init(args=args)
    node = OptimizedTracker()
    try:
        rclpy.spin(node) 
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard interrupt received")
    except Exception as e:
        node.get_logger().error(f"Unexpected error: {str(e)}")
    finally:
        node.shutdown()
        # Ensure rclpy.shutdown() is only called once and after the node's shutdown logic completes
        if rclpy.ok(): # Check if rclpy is still initialized
            rclpy.shutdown()


if __name__ == '__main__':
    main()