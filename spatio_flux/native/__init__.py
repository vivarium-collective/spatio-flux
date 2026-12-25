"""Explicit native spatial operators with precise, limited numerical semantics.

The implicit FiPy-backed DiffusionAdvection on main is NOT replaced.
"""
from pathlib import Path
import subprocess, math

def build_module(output):
    import process_bigraph.native as abi
    output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared",str(Path(__file__).with_name("module.cpp")),
        "-I",str(Path(abi.__file__).parent),"-o",str(output)],check=True)
    return output

def prepare_manifest(path,role,*,grid,count,length,dt,rates,diffusion,max_dt,gains,total):
    if role not in ("reaction","diffusion","sense") or not (grid>=2 and count>=1):
        raise ValueError("invalid spatial role or shape")
    nums=[length,dt,*rates,*diffusion,max_dt,*gains,total]
    if len(rates)!=2 or len(diffusion)!=3 or len(gains)!=2 or any(not math.isfinite(v) or v<0 for v in nums) or min(length,dt,max_dt,total)<=0:
        raise ValueError("invalid spatial parameters")
    path=Path(path).resolve()
    path.write_text(" ".join(map(str,[role,grid,count,*nums]))+"\n")
    return path
