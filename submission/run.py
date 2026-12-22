from __future__ import annotations

import os
import sys
import traceback

from avcsr.runtime.context import Context
from avcsr.runtime.pipeline import run

if __name__ == "__main__":
    code = 0
    try:
        code = run(Context())
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
