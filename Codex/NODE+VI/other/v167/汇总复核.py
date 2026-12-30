"""先用 guard.py 关闭网络。逐版、逐配置在干净进程中做权重复核。"""
import os
import runpy
import sys
from pathlib import Path
import torch
import pandas
import numpy

o=Path(__file__).resolve().parent
torch.set_num_threads(1)
print("version,profile,splits,verified,changed_vs_D,extra_individual_states",flush=True)
for i in sys.argv[1:]:
    for spec in ("full","reduced"):
        pid=os.fork()
        if pid==0:
            sys.argv=[str(o/"权重复核.py"),i,spec]
            runpy.run_path(sys.argv[0],run_name="__main__")
            sys.stdout.flush()
            os._exit(0)
        _,status=os.waitpid(pid,0)
        assert status==0
