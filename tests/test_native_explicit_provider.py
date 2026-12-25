import importlib.util
from pathlib import Path
import pytest
def leaf():
    p=Path(__file__).resolve().parents[1]/"spatio_flux/native/__init__.py"
    s=importlib.util.spec_from_file_location("native_explicit",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def test_manifest(tmp_path):
    m=leaf()
    params=dict(grid=8,count=64,length=8,dt=.005,rates=(.2,.3),diffusion=(.1,.2,.3),max_dt=.1,gains=(1.,2.),total=64.)
    f=m.prepare_manifest(tmp_path/"r.cfg","reaction",**params)
    assert f.read_text().split()[0]=="reaction"
    with pytest.raises(ValueError):m.prepare_manifest(f,"implicit",**params)
    with pytest.raises(ValueError):m.prepare_manifest(f,"diffusion",**{**params,"diffusion":(.1,-.2,.3)})
