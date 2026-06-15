import socket
import socket as stdlib_socket
import struct
import threading
import time

from constants import UDP_RETRY_SLEEP
from core.system_utils import optimize_socket

__all__ = ["RobotComms"]

_STRUCT_FORMAT = "<IffI"
_PACKET_SIZE = struct.calcsize(_STRUCT_FORMAT)


class RobotComms:
    def __init__(self, config):
        comm_cfg = config.get("communication", {})
        self.ip   = comm_cfg.get("esp32_ip",   "192.168.137.123")
        self.port = comm_cfg.get("esp32_port",  12345)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.running          = False
        self._recv_thread     = None
        self.last_error       = None
        self.sequence_number  = 0
        self.robot_ready          = True
        self.pending_request_pos  = False
        self.pending_wait_camera  = False
        self.last_target_time     = 0.0

    def start(self):
        try:
            self.sock.bind(("", self.port))
        except OSError as e:
            print(f"[RobotComms] WARNING: Could not bind to port {self.port}: {e}")
        optimize_socket(self.sock)
        self.sock.settimeout(0.15)
        self.running = True
        self._recv_thread = threading.Thread(target=self._recv_loop, name="robot-recv", daemon=True)
        self._recv_thread.start()
        print(f"[RobotComms] Started — target {self.ip}:{self.port}")

    def stop(self):
        self.running = False
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=1.0)
        try:
            self.sock.close()
        except Exception:
            pass

    def _recv_loop(self):
        while self.running:
            try:
                data, _ = self.sock.recvfrom(64)
                msg = data.decode("utf-8", errors="ignore").strip()
                if msg == "REQUEST_POS":
                    self.pending_request_pos = True
                    print("[RobotComms] ← REQUEST_POS received")
                elif msg == "OKAY":
                    self.robot_ready = True
                    print("[RobotComms] ← OKAY received (robot ready)")
                elif msg == "READY":
                    self.robot_ready = True
                    print("[RobotComms] ← READY received")
                elif msg == "WAITING_FOR_CAMERA":
                    self.pending_wait_camera = True
                    print("[RobotComms] ← WAITING_FOR_CAMERA received")
            except stdlib_socket.timeout:
                pass
            except Exception as e:
                if self.running:
                    self.last_error = str(e)

    def _send_packet(self, x_cm: float, y_cm: float, extra: int) -> bool:
        self.sequence_number += 1
        payload = struct.pack(_STRUCT_FORMAT, self.sequence_number, float(x_cm), float(y_cm), int(extra))
        try:
            self.sock.sendto(payload, (self.ip, self.port))
            self.last_error = None
            return True
        except Exception as e:
            self.last_error = str(e)
            return False

    def send_camera_ready(self) -> bool:
        ok = False
        for i in range(3):
            ok = self._send_packet(0.0, 0.0, extra=2)
            if not ok:
                break
            if i < 2:
                time.sleep(0.001)
        if ok:
            print(f"[RobotComms] → CAMERA_READY seq={self.sequence_number:4d} (3x sent)")
        return ok

    def send_target(self, x_cm: float, y_cm: float) -> bool:
        ok = False
        for i in range(3):
            ok = self._send_packet(x_cm, y_cm, extra=0)
            if not ok:
                break
            if i < 2:
                # Reduced sleep: 0.001→0.0005s, saves ~1ms per TX burst
                time.sleep(UDP_RETRY_SLEEP)
        if ok:
            self.robot_ready = False
            self.last_target_time = time.time()
            print(f"[RobotComms] → BALL_POS seq={self.sequence_number:4d} x={x_cm:+7.1f} y={y_cm:+7.1f}")
        return ok

    def send_robot_pos(self, rx_cm: float, ry_cm: float) -> bool:
        ok = self._send_packet(rx_cm, ry_cm, extra=1)
        if ok:
            self.pending_request_pos = False
            print(f"[RobotComms] → ROBOT_POS seq={self.sequence_number:4d} rx={rx_cm:+7.1f} ry={ry_cm:+7.1f}")
        return ok


if __name__ == "__main__":
    pass
