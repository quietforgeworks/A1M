"""Check a portable representation of the locally signed application, no device access."""
from pathlib import Path
import tempfile,subprocess,os,zipfile,hashlib
root=Path(__file__).resolve().parents[1]
out=root/'验证'/'A1M'
app=next((root/'01_操作台').glob('*.app'))
with tempfile.TemporaryDirectory() as temp:
    copy=Path(temp)/app.name
    subprocess.run(['ditto','--noextattr','--norsrc',str(app),str(copy)],check=True)
    for f in app.rglob('*'):
        if f.is_file():
            assert (copy/f.relative_to(app)).read_bytes()==f.read_bytes()
    subprocess.run(['codesign','--verify','--strict',str(copy)],check=True)
    print('应用有效载荷与工作区相同，无 Finder 附加属性的副本通过严格签名验证。')
    with zipfile.ZipFile(out/'A1M应用包.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in copy.rglob('*'):
            if f.is_file():z.write(f,f.relative_to(temp))
    with zipfile.ZipFile(out/'A1M应用包.zip') as z:
        assert z.testzip() is None
        for f in app.rglob('*'):
            if f.is_file():
                assert z.read(f.relative_to(app.parent).as_posix())==f.read_bytes()
    print('已归档应用包并完成逐文件对比。仍需要工作台根目录的其他组件。')
