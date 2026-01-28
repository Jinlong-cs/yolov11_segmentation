import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

DEPLOY_DIR = Path(__file__).resolve().parent
ROOT_DIR = DEPLOY_DIR.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from tool.Ultralytics_YOLO_Seg_YUV420SP import YoloSegBinaryYUV420SP

PRINT_FLAG = False
PUBLISH_FLAG = False


def _ms(t0: float, t1: float) -> float:
    return (t1 - t0) * 1000.0


class SegmentNode(Node):
    def __init__(self):
        super().__init__('segment_node')

        logging.basicConfig(
            level=logging.INFO,
            format='[%(name)s] [%(asctime)s.%(msecs)03d] [%(levelname)s] %(message)s',
            datefmt='%H:%M:%S'
        )
        self.logger = logging.getLogger("segment_node")

        self.declare_parameter("model_path", "tinynav/models/yolo11n_seg_drivable_bayese_640x352_nv12.bin")
        self.declare_parameter("image_topic", "/camera/camera/infra1/image_rect_raw")
        model_path = self.get_parameter("model_path").value
        self.model = YoloSegBinaryYUV420SP(model_path=model_path)
        self.print_flag = PRINT_FLAG
        self.publish_flag = PUBLISH_FLAG
        self.debug_every = 30 if self.print_flag else 0
        self.frame_idx = 0

        self.bridge = CvBridge()

        # subscriber
        self.left_sub = self.create_subscription(
            Image,
            self.get_parameter("image_topic").value,
            self.left_callback,
            10
        )

        # publish: overlay + mask
        self.overlay_pub = self.create_publisher(Image, '/segment/overlay_image', 10)
        self.mask_pub = self.create_publisher(Image, '/segment/mask_image', 10)  # mask_image
        self.stats_pub = self.create_publisher(Float64MultiArray, '/segment/stats', 10)

        self.logger.info("SegmentNode initialized successfully.")

    def _decode_image(self, msg: Image):
        enc = (msg.encoding or "").lower()
        h, w = int(msg.height), int(msg.width)
        step = int(msg.step)
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        expected = step * h
        if buf.size < expected:
            self.logger.warning(
                f"image buffer too small: size={buf.size} expected={expected} enc={enc}"
            )

        bpp = step // w if w > 0 else 0
        if bpp == 3:
            img = buf[:expected].reshape(h, w, 3)
            if enc == "rgb8":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            return img, enc
        if bpp == 4:
            img = buf[:expected].reshape(h, w, 4)
            if enc == "rgba8":
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return img, enc
        if bpp == 1:
            img_gray = buf[:expected].reshape(h, w)
            img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
            return img_bgr, enc

        # fallback to cv_bridge
        if enc == "rgb8":
            img_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), enc
        img_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        return img_bgr, enc

    def left_callback(self, msg: Image):
        stats_msg = Float64MultiArray()

        start = self.get_clock().now().nanoseconds * 1e-9 - msg.header.stamp.sec - msg.header.stamp.nanosec * 1e-9
        stats_msg.data.append(start)  # input latency

        self.img_process(msg)

        end = self.get_clock().now().nanoseconds * 1e-9 - msg.header.stamp.sec - msg.header.stamp.nanosec * 1e-9
        stats_msg.data.append(end)  # output latency
        stats_msg.data.append(stats_msg.data[1] - stats_msg.data[0])  # processing time

        self.stats_pub.publish(stats_msg)

    def img_process(self, msg: Image):
        self.frame_idx += 1
        do_debug = self.print_flag and self.debug_every > 0 and self.frame_idx % self.debug_every == 0

        t_all0 = time.perf_counter()

        # decode -> BGR
        t0 = time.perf_counter()
        img_bgr, enc = self._decode_image(msg)
            
        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
        t1 = time.perf_counter()

        # preprocess (NV12) + resize/letterbox
        t2 = time.perf_counter()
        nv12_flat, meta = self.model.preprocess_yuv420sp(img_bgr)
        t3 = time.perf_counter()

        # forward
        t4 = time.perf_counter()
        raw = self.model.forward(nv12_flat)
        t5 = time.perf_counter()

        # c -> numpy
        t6 = time.perf_counter()
        outputs = self.model.c2numpy(raw)
        t7 = time.perf_counter()

        # postprocess -> binary mask
        t8 = time.perf_counter()
        mask01, prob = self.model.postprocess_binary(outputs, meta)
        t9 = time.perf_counter()

        # render overlay + mask_u8, for visualization
        t10 = time.perf_counter()
        mask_u8 = (mask01.astype(np.uint8) * 255)
        overlay = None
        if self.publish_flag:
            overlay, mask_u8 = self.model.render(img_bgr, mask01, alpha=0.30)
        t11 = time.perf_counter()

        # publish
        t12 = time.perf_counter()
        mask_msg = self.bridge.cv2_to_imgmsg(mask_u8, encoding='mono8')
        mask_msg.header = msg.header
        self.mask_pub.publish(mask_msg)

        if self.publish_flag and overlay is not None:
            overlay_msg = self.bridge.cv2_to_imgmsg(overlay, encoding='bgr8')
            overlay_msg.header = msg.header
            self.overlay_pub.publish(overlay_msg)
        t13 = time.perf_counter()

        t_all1 = time.perf_counter()

        if do_debug:
            mask_ratio = float(mask_u8.mean() / 255.0)
            prob_stats = (float(prob.min()), float(prob.max()), float(prob.mean()))
            if isinstance(nv12_flat, np.ndarray) and nv12_flat.size:
                inp_stats = (float(nv12_flat.min()), float(nv12_flat.max()), float(nv12_flat.mean()))
            else:
                inp_stats = (0.0, 0.0, 0.0)
            self.logger.info(
                f"[debug] enc={enc} step={int(msg.step)} nv12(min/max/mean)={inp_stats} "
                f"prob(min/max/mean)={prob_stats} mask_ratio={mask_ratio:.4f}"
            )
            meta_info = (
                f"meta(orig={meta['orig_w']}x{meta['orig_h']} "
                f"new={meta['new_w']}x{meta['new_h']} pad={meta['pad_left']},{meta['pad_top']})"
            )
            out_summ = []
            for i, out in enumerate(outputs):
                arr = np.asarray(out)
                out_summ.append(f"{i}:{arr.shape}({float(arr.min()):.3f},{float(arr.max()):.3f})")
            post_stats = getattr(self.model, "last_post_stats", {})
            self.logger.info(f"[debug] {meta_info} outs={';'.join(out_summ)} post={post_stats}")
            self.logger.info(
                "[timing] decode=%.2fms forward=%.2fms c2np=%.2fms "
                "post=%.2fms render=%.2fms publish=%.2fms total=%.2fms"
                % (
                    _ms(t0, t1),
                    _ms(t4, t5),
                    _ms(t6, t7),
                    _ms(t8, t9),
                    _ms(t10, t11),
                    _ms(t12, t13),
                    _ms(t_all0, t_all1),
                )
            )
        
def main(args=None):
    rclpy.init(args=args)
    node = SegmentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
