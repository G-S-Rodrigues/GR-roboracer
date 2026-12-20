"""A small window that drives with the arrow keys: /key_vel out at 10 Hz.

Run it beside `slam.launch.py drive:=teleop`, which turns /key_vel into a
rate-limited /drive (teleop_node.py). Up and Left can be held together
(roboracer_bringup.keyboard). The window must have focus; losing it drops
every key, so the car ramps to a stop. Closing it or Ctrl+C publishes a zero.
"""

import signal
import time
import tkinter

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from roboracer_bringup import keyboard

PUBLISH_MS = 100  # 10 Hz, as key_teleop; under teleop_node's 0.5 s timeout
DEBOUNCE_S = 0.05


class KeyboardNode(Node):
    def __init__(self) -> None:
        super().__init__("roboracer_bringup_keyboard")
        self.gains = keyboard.Gains(
            speed=float(self.declare_parameter("speed", 1.0).value),
            reverse_speed=float(
                self.declare_parameter("reverse_speed", 0.5).value
            ),
            steering=float(self.declare_parameter("steering", 0.35).value),
        )
        self.publisher = self.create_publisher(TwistStamped, "/key_vel", 10)

    def publish(self, linear: float, angular: float) -> None:
        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.twist.linear.x = float(linear)
        message.twist.angular.z = float(angular)
        self.publisher.publish(message)


def main(args=None) -> None:
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = KeyboardNode()
    held = keyboard.HeldKeys()
    debounce = keyboard.Debounce(window=DEBOUNCE_S)

    root = tkinter.Tk()
    root.title("roboracer keyboard")
    status = tkinter.StringVar()
    tkinter.Label(
        root,
        text="Arrows drive (hold Up + Left/Right together).\n"
        "Keep this window focused. Close it to stop.",
        padx=16,
        pady=8,
    ).pack()
    tkinter.Label(root, textvariable=status, font=("Courier", 14)).pack(pady=8)

    def on_press(event) -> None:
        held.press(debounce.press(event.keysym, time.monotonic()))

    def on_release(event) -> None:
        debounce.release(event.keysym, time.monotonic())

    def on_focus_out(_event) -> None:
        held.clear()
        debounce.pending.clear()

    def tick() -> None:
        for key in debounce.due(time.monotonic()):
            held.release(key)
        linear, angular = keyboard.targets(held, node.gains)
        node.publish(linear, angular)
        status.set(f"speed {linear:+.2f} m/s  steer {angular:+.2f} rad")
        rclpy.spin_once(node, timeout_sec=0.0)
        root.after(PUBLISH_MS, tick)

    def close(*_args) -> None:
        held.clear()
        root.quit()

    root.bind("<KeyPress>", on_press)
    root.bind("<KeyRelease>", on_release)
    root.bind("<FocusOut>", on_focus_out)
    root.protocol("WM_DELETE_WINDOW", close)
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, close)
    # Tk only runs Python signal handlers between events; a short poll
    # lets Ctrl+C in the terminal reach close().
    root.after(PUBLISH_MS, tick)
    root.mainloop()

    try:
        for _ in range(3):
            node.publish(0.0, 0.0)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        root.destroy()


if __name__ == "__main__":
    main()
