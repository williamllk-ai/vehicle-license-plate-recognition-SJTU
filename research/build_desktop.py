"""Bundle the Windows GUI and ONNX models in a portable folder."""
from pathlib import Path
from importlib.metadata import distribution
import shutil
import subprocess
import sys
from modules import ROOT, LEGACY_ROOT

BASE = LEGACY_ROOT
OUTPUT = ROOT/'desktop-dist'
NAME = '车牌识别系统-研究版'


def main():
    build = OUTPUT/'.build'
    models = build/'models'
    command = [sys.executable,'-m','PyInstaller','--noconfirm','--windowed','--onedir',
               '--name',NAME,'--paths',str(BASE/'codes'),'--paths',str(ROOT),
               '--collect-binaries','onnxruntime','--distpath',str(OUTPUT/'portable'),
               '--workpath',str(build/'work'),'--specpath',str(build)]
    resources = [
        (BASE/'assets/models/y5fu_640x_sim.onnx','assets/models'),
        (BASE/'assets/models/rpv3_mdict_160_r3.onnx','assets/models'),
        (models/'research_adapter.onnx','assets/models'),
        (models/'research_linear.onnx','assets/models'),
        (BASE/'assets/character_library.npz','assets'),
        (BASE/'assets/fonts','assets/fonts'),
    ]
    for path, destination in resources:
        if not path.exists():
            raise FileNotFoundError(path)
        command += ['--add-data',f'{path};{destination}']
    for package in ('matplotlib','IPython','nbformat','torch','torchvision','ultralytics','onnx'):
        command += ['--exclude-module',package]
    subprocess.run(command+[str(ROOT/'desktop_app.py')],cwd=BASE,check=True)
    target = OUTPUT/'portable'/NAME/'licenses'
    target.mkdir(parents=True,exist_ok=True)
    dependencies = ('numpy','opencv-python-headless','Pillow','onnxruntime',
                    'PySide6-Essentials','shiboken6','protobuf')
    for name in dependencies:
        package = distribution(name)
        for entry in package.files or ():
            if entry.name.lower().startswith(('license','copying','notice')):
                source = Path(package.locate_file(entry))
                if source.is_file():
                    directory = target/name
                    directory.mkdir(exist_ok=True)
                    shutil.copy2(source,directory/('_'.join(entry.parts)))
    shutil.copytree(BASE/'assets/licenses',target/'assets',dirs_exist_ok=True)
    shutil.copy2(BASE/'LICENSE',target/'项目许可证.txt')
    shutil.copy2(BASE/'assets/sources.md',target/'资源来源.md')


if __name__=='__main__':
    main()
