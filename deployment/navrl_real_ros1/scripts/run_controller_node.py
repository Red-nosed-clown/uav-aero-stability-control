#!/usr/bin/env python3
"""ROS entrypoint wrapper for the deployment controller node."""
import os
import sys

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PACKAGE_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from controller_node import main


if __name__ == "__main__":
    main()
