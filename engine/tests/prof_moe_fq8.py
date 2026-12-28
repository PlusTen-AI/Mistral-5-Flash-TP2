#!/usr/bin/env python3
"""prof_moe_fq8.py — (information; a measurement build) test_moe_fitq.py with kernels/moe built under -DM5F_MOE_PROF in
an extension cache of its own: k_fq8's clock64 phase sums a CTA (moe.cu g_fq8p — consumers' tile-queue wait, main loop
and its full waits, epilogue, tiles, row tiles; producer 0's tile take and empty waits) printed after each --pf-stages
arm. The engine's build never has the define. Arguments: test_moe_fitq.py's.
  node, dev container:  python3 engine/tests/prof_moe_fq8.py --fitq2 <dir> --pf-stages 8192 [--skew] [--ab …]"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ext.FLAGS.append("-DM5F_MOE_PROF")
ext.CACHE = ext.CACHE.rstrip("/") + "-prof"
os.environ["M5F_MOE_PROF"] = "1"
sys.argv = [os.path.join(HERE, "test_moe_fitq.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
