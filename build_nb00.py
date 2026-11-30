"""Builds notebooks/00_research_protocol.ipynb with the project source embedded (base64 zip)."""
import base64, io, json, zipfile, pathlib

ROOT = pathlib.Path(__file__).parent
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in ["RESEARCH_PROTOCOL.md", *map(str, ROOT.glob("src/**/*.py")), *map(str, ROOT.glob("tests/*.py"))]:
        p = pathlib.Path(p); p = p if p.is_absolute() else ROOT / p
        z.write(p, p.relative_to(ROOT).as_posix())
B64 = base64.b64encode(buf.getvalue()).decode()

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

cells = [
md("# 00 — Research protocol, novelty verification and mathematical feasibility\n"
   "**Shift-Robust Conformal Context Filtering for RAG** — Phase 1.\n\n"
   "This notebook (1) unpacks the project source into `/kaggle/working/project`, (2) records environment versions, "
   "(3) runs all mathematical unit/statistical tests, (4) runs a synthetic feasibility simulation, "
   "(5) saves config, manifests and logs. CPU only; no internet needed. Runtime ≈ 1–2 min.\n\n"
   "The full protocol (novelty table, definitions, theorems, assumptions) is in `project/RESEARCH_PROTOCOL.md`."),
code("# 1. Unpack project source (embedded so this notebook is self-contained)\n"
     "import base64, io, zipfile, os, sys, pathlib\n"
     "ROOT = pathlib.Path('/kaggle/working/project') if os.path.exists('/kaggle/working') else pathlib.Path('project')\n"
     "ROOT = ROOT.resolve(); ROOT.mkdir(parents=True, exist_ok=True)\n"
     f"SRC_B64 = '{B64}'\n"
     "zipfile.ZipFile(io.BytesIO(base64.b64decode(SRC_B64))).extractall(ROOT)\n"
     "sys.path.insert(0, str(ROOT)); os.chdir(ROOT)\n"
     "print(sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob('*.py')))"),
code("# 2. Reproducibility + environment record\n"
     "import json, platform, random, numpy as np, scipy, sklearn, pandas as pd\n"
     "from src.config import CONFIG, PATHS, ensure_dirs, dump_config\n"
     "random.seed(CONFIG['master_seed']); np.random.seed(CONFIG['master_seed'])\n"
     "ensure_dirs(); cfg_path = dump_config()\n"
     "try:\n    import torch; torch_v = torch.__version__; cuda = torch.cuda.is_available()\nexcept Exception:\n    torch_v, cuda = None, False\n"
     "env = {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,\n"
     "       'sklearn': sklearn.__version__, 'pandas': pd.__version__, 'torch': torch_v, 'cuda_available': cuda}\n"
     "json.dump(env, open(PATHS['logs'] / 'environment_phase1.json', 'w'), indent=2)\n"
     "print('config ->', cfg_path); print(env)"),
code("# 3. Mathematical unit + statistical tests (must all pass)\n"
     "import subprocess\n"
     "r = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/', '--junitxml', str(PATHS['logs'] / 'tests_phase1.xml')],\n"
     "                   capture_output=True, text=True)\n"
     "print(r.stdout[-3000:]); print(r.stderr[-2000:])\n"
     "assert r.returncode == 0, 'Unit tests failed — do not proceed to Phase 2'"),
code("# 4. Feasibility simulation (synthetic; NOT a research result)\n"
     "from src.simulation import run\n"
     "sim = pd.concat([run(seed=s, alpha=a) for s in range(5) for a in CONFIG['alphas']], ignore_index=True)\n"
     "sim.to_csv(PATHS['results'] / 'phase1_feasibility_simulation.csv', index=False)\n"
     "summary = sim.groupby(['regime', 'method', 'alpha'])[['coverage', 'frac_keep_all', 'domain_auc', 'ess_cal']].mean().round(3)\n"
     "summary"),
code("# 5. Phase-1 manifest\n"
     "import hashlib, datetime\n"
     "files = sorted(p for p in ROOT.rglob('*') if p.is_file() and 'pytest_cache' not in str(p) and '__pycache__' not in str(p))\n"
     "manifest = {'phase': 1, 'created_utc': datetime.datetime.utcnow().isoformat(), 'environment': env,\n"
     "            'files': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in files}}\n"
     "json.dump(manifest, open(PATHS['logs'] / 'phase1_manifest.json', 'w'), indent=2)\n"
     "print('PHASE 1 COMPLETE — tests passed; outputs:'); [print(' ', k) for k in manifest['files']]"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "00_research_protocol.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(out, len(B64), "b64 chars")
