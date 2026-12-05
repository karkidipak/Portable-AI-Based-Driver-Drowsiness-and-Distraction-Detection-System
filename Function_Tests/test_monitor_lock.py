import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from server.monitor_lock import MonitorInstanceLock


class MonitorInstanceLockTests(unittest.TestCase):
    def test_second_process_cannot_acquire_camera_monitor_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "monitor.lock"
            script = (
                "import sys; from server.monitor_lock import MonitorInstanceLock; "
                "lock = MonitorInstanceLock(sys.argv[1]); "
                "lock.__enter__()"
            )
            with MonitorInstanceLock(path):
                result = subprocess.run(
                    [sys.executable, "-c", script, str(path)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already running", result.stderr)


if __name__ == "__main__":
    unittest.main()
