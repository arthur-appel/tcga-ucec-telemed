"""Processamento em lotes do TCGA-UCEC na DGX (economiza >700 GB de disco).

Fluxo para cada lote (padrão: 10 lâminas por vez, ~15 GB temporários):
1. Pula automaticamente lâminas que já possuem o arquivo .pt extraído.
2. Baixa o lote de .svs via gdc-client para uma pasta temporária.
3. Para cada .svs:
   - Faz tiling padronizado em 20x (salva coordenadas .csv em data/ucec/tiles/)
   - Salva uma thumbnail leve (.png) em data/ucec/thumbnails/ (para heatmaps futuros)
   - Extrai embeddings na GPU (salva .pt em data/ucec/embeddings/<model>/)
   - Remove o .svs bruto assim que o .pt é validado (a menos que --keep-slides seja usado)

Uso na DGX:
    python scripts/process_ucec_batches.py --model phikon-v2 --batch-slides 10 --batch-size 128 --num-workers 4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
import openslide
import pandas as pd
import torch

# Garante que conseguimos importar src/tiling.py e src/extract_embeddings.py
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tiling import tile_slide
from extract_embeddings import build_extractor, extract_slide_embeddings


def save_slide_thumbnail(slide_path: Path, thumb_path: Path, max_size: int = 1024) -> None:
    if thumb_path.exists():
        return
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    with openslide.OpenSlide(str(slide_path)) as slide:
        thumb = slide.get_thumbnail((max_size, max_size)).convert("RGB")
        thumb.save(thumb_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa em lotes, faz tiling + embeddings na GPU e limpa os .svs brutos."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/ucec/gdc_manifest_tcga_ucec_all.txt"),
        help="Manifest GDC completo",
    )
    parser.add_argument("--gdc-client", type=Path, default=Path("tools/gdc-client"))
    parser.add_argument(
        "--model",
        type=str,
        default="phikon-v2",
        choices=["resnet50", "phikon", "phikon-v2", "uni"],
    )
    parser.add_argument("--batch-slides", type=int, default=10, help="Lâminas por lote (padrão: 10)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size da GPU (padrão: 128)")
    parser.add_argument("--num-workers", type=int, default=4, help="Workers do DataLoader (padrão: 4)")
    parser.add_argument("--target-mpp", type=float, default=0.50, help="MPP alvo (padrão: 0.50 = 20x)")
    parser.add_argument("--min-tissue", type=float, default=0.15, help="Fração mínima de tecido")
    parser.add_argument("--keep-slides", action="store_true", help="Mantém os .svs em vez de apagar")
    args = parser.parse_args()

    if not args.manifest.exists():
        raise SystemExit(f"Manifest não encontrado: {args.manifest}")
    if not args.gdc_client.exists():
        raise SystemExit(f"gdc-client não encontrado em: {args.gdc_client}")

    df_manifest = pd.read_csv(args.manifest, sep="\t")
    tiles_dir = Path("data/ucec/tiles")
    thumbs_dir = Path("data/ucec/thumbnails")
    emb_dir = Path("data/ucec/embeddings") / args.model
    tmp_dir = Path("data/ucec/_batch_tmp")

    emb_dir.mkdir(parents=True, exist_ok=True)

    # Filtra apenas as lâminas que ainda não foram extraídas
    pending_rows = []
    for _, row in df_manifest.iterrows():
        stem = Path(row["filename"]).stem
        if not (emb_dir / f"{stem}.pt").exists():
            pending_rows.append(row)

    print(f"Total no manifest: {len(df_manifest)} | Já prontos: {len(df_manifest) - len(pending_rows)} | Pendentes: {len(pending_rows)}")
    if not pending_rows:
        print("Todas as lâminas já foram processadas!")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Carregando extrator '{args.model}' em {device}...")
    model, embed_dim = build_extractor(args.model, device)
    print(f"Extrator pronto (dim={embed_dim}).")

    df_pending = pd.DataFrame(pending_rows).reset_index(drop=True)
    total_batches = (len(df_pending) + args.batch_slides - 1) // args.batch_slides

    for b_idx in range(total_batches):
        start = b_idx * args.batch_slides
        end = min(start + args.batch_slides, len(df_pending))
        batch_df = df_pending.iloc[start:end]

        print("\n" + "=" * 72)
        print(f"LOTE {b_idx + 1}/{total_batches} — {len(batch_df)} lâminas ({batch_df['size'].sum() / 1024**3:.1f} GB)")
        print("=" * 72)

        tmp_dir.mkdir(parents=True, exist_ok=True)
        mini_manifest = tmp_dir / "batch_manifest.txt"
        batch_df.to_csv(mini_manifest, sep="\t", index=False)

        # 1. Download do lote via gdc-client
        cmd = [str(args.gdc_client), "download", "-m", str(mini_manifest), "-d", str(tmp_dir)]
        subprocess.run(cmd, check=False)

        # 2. Processa cada .svs baixado neste lote
        svs_files = sorted(tmp_dir.rglob("*.svs"))
        for svs_path in svs_files:
            stem = svs_path.stem
            out_pt = emb_dir / f"{stem}.pt"
            try:
                tile_info = tile_slide(
                    slide_path=svs_path,
                    tiles_dir=tiles_dir,
                    viz_dir=Path("images/ucec/tiling"),
                    patch_size=224,
                    target_mpp=args.target_mpp,
                    min_tissue=args.min_tissue,
                    save_viz=False,
                )
                if tile_info["num_patches"] == 0:
                    print(f"[AVISO] 0 patches em {svs_path.name} — pulando extração.")
                    continue

                save_slide_thumbnail(svs_path, thumbs_dir / f"{stem}_thumb.png")

                emb_info = extract_slide_embeddings(
                    slide_path=svs_path,
                    tiles_csv=Path(tile_info["tiles_csv"]),
                    out_pt=out_pt,
                    model=model,
                    model_name=args.model,
                    read_size=tile_info["read_size_l0"],
                    patch_size=tile_info["patch_size_out"],
                    slide_mpp=tile_info["slide_mpp"],
                    device=device,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                )
                print(f"[OK] {svs_path.name[:28]}... | shape={emb_info['shape']}")
            except Exception as exc:
                print(f"[ERRO] Falha em {svs_path.name}: {exc}")
            finally:
                if not args.keep_slides and svs_path.exists():
                    svs_path.unlink()

        # Limpa pastas vazias do lote temporário
        if not args.keep_slides and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\nProcessamento em lotes finalizado!")


if __name__ == "__main__":
    main()
