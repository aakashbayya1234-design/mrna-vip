from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
OUTPUT_DIR = ROOT / 'outputs'
FIGURES_DIR = OUTPUT_DIR / 'figures'
REPORTS_DIR = OUTPUT_DIR / 'reports'
CHROMA_DIR = OUTPUT_DIR / 'chroma_store'
for directory in (OUTPUT_DIR, FIGURES_DIR, REPORTS_DIR, CHROMA_DIR):
    directory.mkdir(parents=True, exist_ok=True)
DISCLAIMER = ('Student engineering project output — not real clinical guidance. '
              'This educational case study must not be used to make medical, dosing, '
              'vaccination, or treatment decisions. Refer all clinical decisions to qualified clinicians and current official product information.')
