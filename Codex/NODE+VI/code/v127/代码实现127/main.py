"""仅 v127。父进程不读任何行、权重和真值。Linux 下每个子任务独占文件描述符。"""
import argparse
import ctypes as ct
import errno
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from data_process import create_inputs, PROFILE, ARM, HERE, DATA, QUERY, fit_scaler, require, features
from model import NeuroPK_Phase2
from train import fit_base, set_seed
from predict import predict_test, forecast

JOBS = [(f"r{s}_{i}",42+i) for s in [42,43,44] for i in range(5)]
JOBS += [(f"t{y}",47+i) for i,y in enumerate([2019,2021,2023])]
O = HERE.parents[2] / "other/v127"
PREFIX = PROFILE+"_"+ARM


def lockdown():
    """数据读入前，工作进程禁止打开新路径、连接网络或启动外部程序。"""
    lib = ct.CDLL("libseccomp.so.2",use_errno=True)
    lib.seccomp_init.restype = ct.c_void_p
    ctx = ct.c_void_p(lib.seccomp_init(0x7fff0000))
    assert ctx.value
    for name in ("open","openat","openat2","creat","open_by_handle_at","io_uring_setup",
                 "socket","connect","execve","execveat","ptrace","process_vm_readv","pidfd_getfd"):
        num = lib.seccomp_syscall_resolve_name(name.encode())
        assert num>=0 and lib.seccomp_rule_add(ctx,0x50000|errno.EACCES,num,0)==0
    assert lib.seccomp_load(ctx)==0
    lib.seccomp_release(ctx)
    try:
        os.open("/dev/null", os.O_RDONLY)
    except PermissionError:
        return
    raise RuntimeError("文件隔离未生效")


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


@torch.no_grad()
def check_clock(net,inputs,rates):
    static,clinical,segments=inputs[:3]
    e=net.static_encoder(static,clinical[:,-1].long()-1)
    a,d,g=segments.unbind(-1)
    span=(d+g).max(1).values
    centroid=((a/a.sum(1,keepdim=True))*(g+d*.5)).sum(1)
    shape=torch.stack([(span/3.).log(),2*centroid/span-1],1)
    gate=2*net.gate(shape).sigmoid()
    hours=span.new_tensor([1.,2.,4.,8.,16.,32.,64.,128.,256.])
    w=1/(1+hours/span[:,None])
    assert (w.diff(dim=1)<0).all() and (w>0).all() and (w<1).all()
    features_by_knot=e[:,None,:]*(1+w[:,:,None]*(gate[:,None,:]-1))
    expected=(features_by_knot*net.velocity.weight).sum(-1)+net.velocity.bias
    torch.testing.assert_close(expected.tanh().exp(),rates[:,1:],rtol=2e-6,atol=1e-6)


def block_inputs(m,q,scaler,expected,seed):
    for col in ["MTX","7-OH MTX","CL","MAP","EBE","obs","patient","year","count","sequence",
                "target","future_dose","posterior","CysC","feedback","MTX_previous","Cr" if PROFILE=="reduced" else "first_year"]:
        try:
            predict_test(m,q.iloc[:1].assign(**{col:0}),scaler)
        except ValueError:
            pass
        else:
            raise AssertionError("接受了禁用列 "+col)
    def compare(frame,p):
        np.testing.assert_allclose(predict_test(m,frame,scaler),p,rtol=3e-5,atol=1e-10)
    ren=q.copy()
    ren["group_id"]=-pd.factorize(q.group_id)[0]-10
    for part in np.array_split(np.random.default_rng(seed).permutation(len(q)),3):
        compare(ren.iloc[part], expected[part])
    # 每点独自作为新疗程。另抽三点逐次无上下文运行。
    ren["group_id"]=np.arange(len(q))
    compare(ren,expected)
    for j in (0,len(q)//2,len(q)-1):
        compare(q.iloc[[j]],expected[[j]])
    scaled=q.copy()
    scaled[["AMT_0","AMT_1","AMT_2"]]*=1.25
    compare(scaled,expected*1.25)


def perform(kind,name,seed,control):
    start=time.monotonic()
    tag=PREFIX+"_"+name+("_control" if control else "")
    weights=HERE/"model"/(tag+".pt")
    pred=DATA/"pred"/(tag+".npy")
    tr=kind=="fit"
    src=[DATA/PROFILE/(name+(".fit.csv" if tr else ".query.csv"))]
    if not tr:
        src.append(weights)
    dst=weights if tr else pred
    # 父进程 fork 时还没有加载任何患者数据，关闭其他文件描述符。
    os.closerange(3,1+max(map(int,os.listdir("/proc/self/fd"))))
    handles=[p.open("rb") for p in src]
    output=dst.open("xb")
    lockdown()
    payloads=[h.read() for h in handles]
    for h in handles:
        h.close()
    frame=pd.read_csv(io.BytesIO(payloads[0]),float_precision="round_trip")
    set_seed(seed)
    buf=io.BytesIO()
    trace=dict(task=tag,kind=kind,seed=seed,n=len(frame),pid=os.getpid(),seccomp=True,
               files=[str(p.relative_to(HERE)) for p in src],sha_in=[sha(b) for b in payloads],
               file_out=str(dst.relative_to(HERE)))
    if tr:
        require(list(frame)==["patient"]+QUERY+["MTX"],"训练白名单错误")
        require(np.isfinite(frame.MTX).all() and frame.MTX.gt(0).all(),"训练标签异常")
        scaler=fit_scaler(frame)
        model=fit_base(frame,scaler)
        state=model.state_dict()
        trace["initial"]=model.init_digest
        trace["fixed_verified"]=True
        if ARM=="P":
            assert model.net.head.weight[2:].count_nonzero()==0
        assert all(torch.isfinite(w).all() for w in state.values())
        data={"task":PREFIX+"_"+name,"state":state,"scaler":scaler}
        torch.save(data,buf)
        trace["scaler"]=sha(json.dumps(scaler).encode())
        trace["state"]=sha(b"".join(k.encode()+v.numpy().tobytes() for k,v in state.items()))
    else:
        require(list(frame)==QUERY,"查询白名单错误")
        loaded=torch.load(io.BytesIO(payloads[1]),map_location="cpu",weights_only=True)
        require(loaded["task"]==PREFIX+"_"+name,"权重属于其他划分")
        m=NeuroPK_Phase2()
        m.load_state_dict(loaded["state"],strict=True)
        m.eval()
        with torch.no_grad():
            inputs=create_inputs(frame,loaded["scaler"])
            point,lo,hi=forecast(m,inputs)
            result=point.numpy()
            trace["am_gm"]=True
            trace["noise"]=float(m.log_noise.exp())
            loc,r=m.net(*inputs[:3])
            early=r[:,1:6].std(0).min()
            cl=loc[:,0].exp().std()
            assert early>0 and cl>0 and r[:,6:].std(0).min()>0
            if ARM=="P":
                assert m.net.head.weight[2:].count_nonzero()==0
                expected=m.net.typical(inputs[1])[:,2:]+m.net.head.bias[2:]
                assert torch.equal(loc[:,2:],expected)
            if ARM=="X":
                check_clock(m.net,inputs,r)
            trace.update(structure=True,early_sd=float(early),cl_sd=float(cl))
        require(result.shape==(len(frame),),"预测维度")
        block_inputs(m,frame,loaded["scaler"],result,seed)
        np.save(buf,torch.stack((point,lo,hi),dim=1).numpy(),allow_pickle=False)
        trace["query_tests"]=True
    binary=buf.getvalue()
    output.write(binary)
    output.close()
    trace.update(sha_out=sha(binary),seconds=round(time.monotonic()-start,3))
    os.write(1,(json.dumps(trace,ensure_ascii=False)+"\n").encode())


def worker(kind,name,seed,control):
    pid=os.fork()
    if pid==0:
        try:
            perform(kind,name,seed,control)
            os._exit(0)
        except BaseException as e:
            msg=[type(e).__name__,str(e)]
            tb=e.__traceback__
            while tb:
                msg.append(f"{tb.tb_frame.f_code.co_filename} {tb.tb_lineno}")
                tb=tb.tb_next
            print("WORKER ERROR",kind,name,*msg,file=sys.stderr,flush=True)
            os._exit(1)
    return pid


def warm():
    # 只初始化 CPU 和序列化依赖，模型无训练数据，子进程重置种子。
    model = NeuroPK_Phase2()
    model.net.static_encoder(torch.zeros(1,len(features)),torch.zeros(1,dtype=torch.long))
    buf = io.BytesIO()
    torch.save(model.state_dict(),buf)
    buf.seek(0)
    torch.load(buf,weights_only=True)
    np.testing.assert_allclose([1.],[1.])
    np.polynomial.hermite_e.hermegauss(3)


def run(control,workers):
    if not __debug__ or workers < 1:
        raise RuntimeError("必须启用 Python 断言")
    set_seed(42)
    # 惰性依赖预载不触及患者表，子进程在读入获准的输入前已封闭 open 系统调用。
    warm()
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    torch.optim.LBFGS([torch.nn.Parameter(torch.zeros(1))])
    pd.read_csv(io.StringIO("a\n1\n"),float_precision="round_trip")
    pending=list(JOBS[:1] if control else JOBS)
    running={}
    failed=False
    while running or (pending and not failed):
        while len(running)<workers and pending and not failed:
            name,seed=pending.pop(0)
            running[worker("fit",name,seed,control)]=("fit",name,seed)
        pid,code=os.wait()
        kind,name,seed=running.pop(pid)
        if code!=0:
            failed=True
        elif kind=="fit" and not failed:
            running[worker("infer",name,seed,control)]=("infer",name,seed)
    if failed:
        raise RuntimeError("子任务中止，禁止评价不完整结果")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--control",action="store_true")
    args=parser.parse_args()
    run(args.control,args.workers)
