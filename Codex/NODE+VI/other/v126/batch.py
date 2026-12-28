"""仅预热依赖，按进程独立载入本折代码。调度进程不解析临床记录。"""
import os
import sys
import runpy
from pathlib import Path
import torch
import pandas as pd
from scipy.linalg import expm
import numpy as np

O=Path(__file__).resolve().parent
R=O/'runtime'
D=Path('data/private')
sys.path.insert(0,str(Path.cwd()))
torch.set_num_threads(1)
torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
torch.optim.LBFGS([torch.nn.Parameter(torch.zeros(1))])
mode=sys.argv[1]
jobs=[(p,a) for p in ('full','reduced') for a in ('base','P','X')]
if mode=='base':
    jobs=jobs[:1]
elif mode=='fit':
    jobs=jobs[1:]


def child(task,p,a):
    pid=os.fork()
    if pid:
        return pid
    try:
        os.environ.update(MTX_PROFILE=p,MTX_ARM=a)
        file={'shuffle':O/'access.py','run':Path('main.py'),'control':Path('main.py'),
              'blind':O/'blind.py','synthetic':O/'synthetic.py'}[task]
        args={'control':['--control'],'shuffle':['shuffle']}.get(task,[])
        sys.argv=[str(file),*args]
        if task!='synthetic':
            log=R/f"{p}_{a}.{task}.json{'' if task=='shuffle' else 'l'}"
            with log.open('xb') as output:
                os.dup2(output.fileno(),1)
        runpy.run_path(str(file),run_name='__main__')
        sys.stdout.flush()
        os._exit(0)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)


def schedule(task,targets,workers):
    pending=list(targets)
    active=set()
    failed=False
    while active or (pending and not failed):
        while not failed and pending and len(active)<workers:
            active.add(child(task,*pending.pop(0)))
        pid,status=os.wait()
        active.remove(pid)
        failed=failed or status!=0
    if failed:
        raise RuntimeError(task)


if mode=='prepare':
    schedule('synthetic',[('full','X'),('reduced','X')],2)
elif mode=='blind':
    schedule('blind',jobs,3)
elif mode in ['base','fit']:
    for p,a in jobs:
        print('fit',p,a,flush=True)
        schedule('run',[(p,a)],1)
    # 正式任务结束后统一交换评价文件，另一个进程验证交换。在置乱状态下独立重训。
    assert not (D/'actual.csv').exists()
    (D/'r42_0.csv').rename(D/'actual.csv')
    try:
        (D/'permuted.csv').rename(D/'r42_0.csv')
        try:
            schedule('shuffle',jobs,3)
            schedule('control',jobs,4)
        finally:
            (D/'r42_0.csv').rename(D/'permuted.csv')
    finally:
        (D/'actual.csv').rename(D/'r42_0.csv')
else:
    raise ValueError(mode)
