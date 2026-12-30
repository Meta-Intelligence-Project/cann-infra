"""Zero-install autoloader for read-only conda environments.

When using a read-only conda environment where `pip install` is not allowed, simply run
`bash build_all.sh` and prepend this directory to PYTHONPATH:

    export PYTHONPATH=/path/to/causal-wam-ascendc:$PYTHONPATH

Python automatically imports `sitecustomize` at startup; this registers the lightweight
import hook for Causal-WAM-Veomni without modifying either the conda environment or the
Causal-WAM-Veomni repository. Set `CAUSAL_WAM_ASCENDC=0` to disable completely.
"""

import os

if os.environ.get("CAUSAL_WAM_ASCENDC", "1") not in ("0", "false", "False", ""):
    try:
        from causal_wam_ascendc.autoload import install_import_hook

        install_import_hook()
    except Exception:
        pass
