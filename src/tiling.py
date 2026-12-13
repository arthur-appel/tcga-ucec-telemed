"""Segmentação de tecido e geração de coordenadas de patches (tiling) padronizados por MPP.

Não salva milhares de PNGs no disco: salva apenas as coordenadas (x, y) no nível 0
e o tamanho de leitura (read_size) necessário para padronizar todas as lâminas
para a mesma resolução física (padrão: 20x = 0.50 µm/px, patch final 224x224 px).

Projetado para ser conservador na retenção de tecido (min_tissue=0.15), evitando
cortar bordas de tumor ou microfragmentos relevantes.

Uso:
    .venv/bin/python src/tiling.py data/ucec/slides/
    .venv/bin/python src/tiling.py data/ucec/slides/ --min-tissue 0.15 --target-mpp 0.50
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import openslide
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def detect_dataset_name(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for name in ("ucec", "surgen", "tcga", "panda", "camelyon", "cptac"):
        if name in parts:
            return name
    return "other"


def build_tissue_mask(thumb_rgb: np.ndarray) -> np.ndarray:
    """Cria máscara booleana de tecido H&E (True = tecido, False = fundo/artefato).

    Regras conservadoras para não perder bordas ou regiões claras de tumor:
    - Descarta fundo branco puro (brilho alto + saturação muito baixa)
    - Descarta bordas/sombras pretas puras do scanner
    - Descarta caneta verde de patologista (tecido H&E nunca é verde)
    """
    rgb = thumb_rgb.astype(np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    gray = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)

    is_white_bg = (gray >= 232) & (sat <= 12)
    is_black_artifact = gray <= 25
    is_gray_artifact = sat <= 12  # sombras cinzas de scanner e poeira fora de foco (sem cor H&E)
    is_green_pen = (g > r + 12) & (g > b + 12)

    tissue_mask = ~(is_white_bg | is_black_artifact | is_gray_artifact | is_green_pen)
    return tissue_mask


def get_slide_mpp(slide: openslide.OpenSlide, default_mpp: float = 0.25) -> float:
    mpp_x = slide.properties.get("openslide.mpp-x")
    if mpp_x is not None:
        return float(mpp_x)
    obj = slide.properties.get("openslide.objective-power")
    if obj is not None:
        return 10.0 / float(obj)  # 40x -> 0.25, 20x -> 0.50
    return default_mpp


def tile_slide(
    slide_path: Path,
    tiles_dir: Path,
    viz_dir: Path,
    patch_size: int = 224,
    target_mpp: float = 0.50,
    min_tissue: float = 0.15,
    overlap: float = 0.0,
    save_viz: bool = True,
) -> dict:
    with openslide.OpenSlide(str(slide_path)) as slide:
        w, h = slide.dimensions
        slide_mpp = get_slide_mpp(slide)

        # Calcula quantos pixels no Nível 0 equivalem a patch_size em target_mpp
        scale = target_mpp / slide_mpp
        read_size = max(patch_size, int(round(patch_size * scale)))
        step = max(1, int(round(read_size * (1.0 - overlap))))

        # Gera thumbnail rápida para segmentação de tecido (~1024-2048 px no maior lado)
        thumb_max = 1536
        thumb = slide.get_thumbnail((thumb_max, thumb_max)).convert("RGB")
        thumb_np = np.array(thumb)
        th, tw = thumb_np.shape[:2]
        tissue_mask = build_tissue_mask(thumb_np)

        sx = tw / w
        sy = th / h

        coords = []
        # Itera na grade completa garantindo que não corte bordas parciais do tecido
        for y in range(0, h - read_size + 1, step):
            ty0 = int(y * sy)
            ty1 = max(ty0 + 1, min(th, int((y + read_size) * sy)))
            for x in range(0, w - read_size + 1, step):
                tx0 = int(x * sx)
                tx1 = max(tx0 + 1, min(tw, int((x + read_size) * sx)))
                frac = float(tissue_mask[ty0:ty1, tx0:tx1].mean())
                if frac >= min_tissue:
                    coords.append((x, y, round(frac, 4)))

    tiles_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tiles_dir / f"{slide_path.stem}_tiles.csv"
    df_tiles = pd.DataFrame(coords, columns=["x", "y", "tissue_frac"])
    df_tiles.to_csv(csv_path, index=False)

    if save_viz:
        viz_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        axes[0].imshow(thumb_np)
        axes[0].set_title(f"Lâmina original\n{w} x {h} px | MPP={slide_mpp:.4f}")
        axes[0].axis("off")

        axes[1].imshow(thumb_np)
        rw = read_size * sx
        rh = read_size * sy
        for x, y, _ in coords:
            rect = patches.Rectangle(
                (x * sx, y * sy), rw, rh, linewidth=0.5, edgecolor="lime", facecolor="none"
            )
            axes[1].add_patch(rect)
        axes[1].set_title(
            f"Patches selecionados: {len(coords)}\n"
            f"read_size={read_size}px -> {patch_size}px (@{target_mpp} µm/px) | min_tissue={min_tissue}"
        )
        axes[1].axis("off")

        fig.suptitle(slide_path.name, fontsize=10)
        plt.tight_layout()
        viz_path = viz_dir / f"{slide_path.stem}_tiling.png"
        fig.savefig(viz_path, dpi=150)
        plt.close(fig)

    return {
        "slide_name": slide_path.name,
        "width": w,
        "height": h,
        "slide_mpp": round(slide_mpp, 4),
        "target_mpp": target_mpp,
        "read_size_l0": read_size,
        "patch_size_out": patch_size,
        "num_patches": len(coords),
        "tiles_csv": str(csv_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera coordenadas de patches padronizados por MPP e imagem de conferência."
    )
    parser.add_argument("slides_dir", type=Path, help="Pasta com arquivos .svs/.tiff (ou arquivo único)")
    parser.add_argument("--patch-size", type=int, default=224, help="Tamanho final do patch (padrão: 224)")
    parser.add_argument("--target-mpp", type=float, default=0.50, help="MPP alvo em µm/px (padrão: 0.50 = 20x)")
    parser.add_argument(
        "--min-tissue",
        type=float,
        default=0.15,
        help="Fração mínima de tecido no patch (padrão: 0.15 para preservar bordas)",
    )
    parser.add_argument("--overlap", type=float, default=0.0, help="Sobreposição entre patches (0.0 a 0.5)")
    parser.add_argument("--no-viz", action="store_true", help="Não salvar imagens de conferência")
    args = parser.parse_args()

    if args.slides_dir.is_file():
        files = [args.slides_dir]
        dataset = detect_dataset_name(args.slides_dir)
    else:
        files = sorted(
            p for p in args.slides_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".svs", ".tif", ".tiff"}
        )
        dataset = detect_dataset_name(args.slides_dir)

    if not files:
        raise SystemExit(f"Nenhuma lâmina .svs/.tiff encontrada em: {args.slides_dir}")

    tiles_dir = Path("data") / dataset / "tiles"
    viz_dir = Path("images") / dataset / "tiling"

    summary = []
    for slide_path in files:
        info = tile_slide(
            slide_path=slide_path,
            tiles_dir=tiles_dir,
            viz_dir=viz_dir,
            patch_size=args.patch_size,
            target_mpp=args.target_mpp,
            min_tissue=args.min_tissue,
            overlap=args.overlap,
            save_viz=not args.no_viz,
        )
        summary.append(info)
        print(
            f"[OK] {info['slide_name'][:25]}... | MPP={info['slide_mpp']} -> "
            f"read={info['read_size_l0']}px | {info['num_patches']:5d} patches"
        )

    df_sum = pd.DataFrame(summary)
    sum_path = tiles_dir / "tiling_summary.csv"
    df_sum.to_csv(sum_path, index=False)
    print(f"\nResumo salvo em: {sum_path}")
    if not args.no_viz:
        print(f"Imagens de conferência salvas em: {viz_dir}/")


if __name__ == "__main__":
    main()
