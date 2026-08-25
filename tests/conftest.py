# -*- coding: utf-8 -*-
"""pytest 公共夹具：把仓库根目录塞进 sys.path，测试里直接 import 各包。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
