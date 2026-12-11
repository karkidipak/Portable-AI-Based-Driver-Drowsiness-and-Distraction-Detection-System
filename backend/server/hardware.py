"""Raspberry Pi buzzer and RGB LED hardware controller."""

import os
import atexit

BUZZER_PINS = (26, 16, 23)
LED_PINS = {"red": 17, "green": 27, "blue": 22}


class HardwareController:
    def __init__(self):
        self._enabled = False
        self._buzzers = []
        self._rgb_led = None
        self._last_alert = (False, False, False)

        enabled = os.environ.get("AUTONOMOUS_BUZZER_ENABLED", "0").strip().lower()
        if enabled not in {"1", "true", "yes", "on"}:
            return

        try:
            from gpiozero import OutputDevice, RGBLED

            active_high = os.environ.get("AUTONOMOUS_BUZZER_ACTIVE_HIGH", "1").strip().lower() in {
                "1", "true", "yes", "on"
            }
            pins = (
                int(os.environ.get("AUTONOMOUS_BUZZER_1_PIN", "26")),
                int(os.environ.get("AUTONOMOUS_BUZZER_2_PIN", "16")),
                int(os.environ.get("AUTONOMOUS_BUZZER_3_PIN", "23")),
            )
            self._buzzers = [
                OutputDevice(pin, active_high=active_high, initial_value=False)
                for pin in pins
            ]

            common_cathode = os.environ.get("AUTONOMOUS_RGB_COMMON_CATHODE", "1").strip().lower() in {
                "1", "true", "yes", "on"
            }
            self._rgb_led = RGBLED(
                red=int(os.environ.get("AUTONOMOUS_LED_RED_PIN", "17")),
                green=int(os.environ.get("AUTONOMOUS_LED_GREEN_PIN", "27")),
                blue=int(os.environ.get("AUTONOMOUS_LED_BLUE_PIN", "22")),
                active_high=common_cathode,
            )
            self._enabled = True
            self._last_alert = (True, True, True)
            self.set_clear()
            print("[INFO] Raspberry Pi buzzer and RGB LED controller enabled.", flush=True)
        except Exception as exc:
            print("[WARN] Could not initialize Raspberry Pi hardware: %s" % exc, flush=True)
            self._enabled = False

    def update_alert(self, drowsiness=False, distraction=False, phone=False):
        state = (bool(drowsiness), bool(distraction), bool(phone))
        if not self._enabled or state == self._last_alert:
            return

        self._last_alert = state
        hazard_active = any(state)
        for buzzer in self._buzzers:
            buzzer.on() if hazard_active else buzzer.off()

        if not hazard_active:
            self._rgb_led.color = (0.0, 1.0, 0.0)
        elif drowsiness:
            self._rgb_led.color = (1.0, 0.0, 0.0)
        elif phone:
            self._rgb_led.color = (0.0, 0.0, 1.0)
        else:
            self._rgb_led.color = (1.0, 0.4, 0.0)

    def set_clear(self):
        self.update_alert(False, False, False)

    def close(self):
        if not self._enabled:
            return
        for buzzer in self._buzzers:
            buzzer.off()
        if self._rgb_led is not None:
            self._rgb_led.off()
        for buzzer in self._buzzers:
            buzzer.close()
        if self._rgb_led is not None:
            self._rgb_led.close()
        self._enabled = False


_controller = HardwareController()
atexit.register(_controller.close)


def update_alert(drowsiness=False, distraction=False, phone=False):
    _controller.update_alert(drowsiness=drowsiness, distraction=distraction, phone=phone)


def close_hardware():
    _controller.close()
