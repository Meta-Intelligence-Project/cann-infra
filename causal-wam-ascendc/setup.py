import os
import subprocess
import sys
from pathlib import Path
from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.command.install_lib import install_lib

ROOT = Path(__file__).resolve().parent
PTH_NAME = "causal_wam_ascendc_autoload.pth"
PTH_CONTENT = (
    "import os; "
    "os.environ.get('CAUSAL_WAM_ASCENDC', '1') not in ('0', 'false', 'False', '') "
    "and __import__('causal_wam_ascendc.autoload').autoload.install_import_hook()\n"
)


class BuildAscendC(build_py):
    """Compile Ascend C++ kernels & PyBind11 extension via build_all.sh before packaging."""

    def run(self):
        if os.environ.get("CAUSAL_WAM_SKIP_BUILD", "0") != "1":
            env = os.environ.copy()
            env["PYTHON"] = sys.executable
            subprocess.check_call(["bash", str(ROOT / "build_all.sh")], cwd=str(ROOT), env=env)
        super().run()


class InstallLibWithPth(install_lib):
    """Install a lightweight .pth autoloader into site-packages for zero-code-change activation."""

    def run(self):
        super().run()
        self._pth_out = None
        if os.environ.get("CAUSAL_WAM_NO_PTH", "0") != "1":
            pth_path = Path(self.install_dir) / PTH_NAME
            pth_path.write_text(PTH_CONTENT, encoding="utf-8")
            self._pth_out = str(pth_path)

    def get_outputs(self):
        outputs = list(super().get_outputs())
        pth_out = getattr(self, "_pth_out", None)
        if pth_out and pth_out not in outputs:
            outputs.append(pth_out)
        return outputs


setup(
    name="causal-wam-ascendc",
    version="0.1.0",
    packages=find_packages(include=["causal_wam_ascendc", "causal_wam_ascendc.*"]),
    package_data={
        "causal_wam_ascendc": ["*.so"],
    },
    include_package_data=True,
    cmdclass={
        "build_py": BuildAscendC,
        "install_lib": InstallLibWithPth,
    },
)
