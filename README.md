# Patologia Digital — UFSC / Lab de Telemedicina

Projeto de detecção de câncer e mutações genéticas em Whole Slide Images (WSI) usando embeddings + Weakly Supervised Learning (MIL), com SurGen como baseline.

## Estrutura
- `data/` — amostras locais de WSI (`.gitignore` bloqueia arquivos pesados):
  - `data/surgen/` (`.czi`)
  - `data/tcga/` (`.svs`)
  - `data/panda/` (`.tiff` + `train.csv`)
- `src/` — código-fonte Python (ex: `inspect_wsi.py`)
- `scripts/` — scripts reprodutíveis de download e utilidades
- `notebooks/` — exploração em Jupyter
- `tools/` — binários locais como `gdc-client` (não versionados no Git)

## Setup do Ambiente

### ThinkPad (Linux, CPU)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### PC com RTX / vLab NVIDIA DGX (CUDA)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
```

## Uso Rápido

Baixar as 5 amostras do PANDA + `train.csv` (requer `~/.kaggle/kaggle.json`):
```bash
bash scripts/download_panda_sample.sh
```

Inspecionar lâminas baixadas em `data/`:
```bash
.venv/bin/python src/inspect_wsi.py data/
```
