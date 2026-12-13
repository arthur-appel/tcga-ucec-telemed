"""Inspeção de Whole Slide Images (WSI) nos formatos .czi, .svs e .tiff.

Mostra dimensões, níveis da pirâmide (zoom), MPP e labels, além de gerar
imagens de exemplo (lâmina inteira + patch 512x512 em resolução máxima +
comparativo lado a lado) na pasta images/<dataset>/.

Uso:
    .venv/bin/python src/inspect_wsi.py data/                 # inspeciona tudo e gera preview de 1 exemplo por dataset
    .venv/bin/python src/inspect_wsi.py data/ --all-images    # gera preview para todas as lâminas
    .venv/bin/python src/inspect_wsi.py data/tcga/slides/arquivo.svs
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

SUPPORTED_EXTS = {".czi", ".svs", ".tif", ".tiff"}


def format_mb(path: Path) -> str:
    return f"{path.stat().st_size / (1024 * 1024):.1f} MB"


def detect_dataset_name(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for name in ("ucec", "surgen", "tcga", "panda", "camelyon", "cptac"):
        if name in parts:
            return name
    return "other"


def find_tissue_patch_origin(
    thumb_rgb: np.ndarray,
    full_w: int,
    full_h: int,
    patch_size: int = 512,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int]:
    """Escolhe uma coordenada (x, y) no nível 0 que contenha tecido (evita fundo branco/preto)."""
    th, tw = thumb_rgb.shape[:2]
    scale_x = full_w / max(tw, 1)
    scale_y = full_h / max(th, 1)

    # Converte para escala de cinza e calcula saturação simples (max - min por pixel)
    # Tecido corado com H&E (rosa/roxo) tem boa saturação e brilho intermediário (nem branco nem preto)
    gray = thumb_rgb.mean(axis=2)
    sat = thumb_rgb.max(axis=2).astype(np.float32) - thumb_rgb.min(axis=2).astype(np.float32)
    tissue_mask = (gray > 40) & (gray < 215) & (sat > 15)

    # Tamanho aproximado do patch no espaço da thumbnail (mínimo 4x4 px para avaliar)
    win_w = max(4, int(round(patch_size / scale_x)))
    win_h = max(4, int(round(patch_size / scale_y)))

    best_score = -1.0
    best_tx, best_ty = tw // 2, th // 2

    step_x = max(1, win_w // 2)
    step_y = max(1, win_h // 2)

    for ty in range(0, max(1, th - win_h), step_y):
        for tx in range(0, max(1, tw - win_w), step_x):
            sub_mask = tissue_mask[ty : ty + win_h, tx : tx + win_w]
            tissue_frac = float(sub_mask.mean())
            if tissue_frac < 0.3:
                continue
            sub_sat = float(sat[ty : ty + win_h, tx : tx + win_w].mean())
            sub_std = float(gray[ty : ty + win_h, tx : tx + win_w].std())
            score = tissue_frac * (sub_sat + sub_std)
            if score > best_score:
                best_score = score
                best_tx, best_ty = tx, ty

    px = int(best_tx * scale_x)
    py = int(best_ty * scale_y)
    px = max(0, min(px, max(0, full_w - patch_size)))
    py = max(0, min(py, max(0, full_h - patch_size)))
    return offset_x + px, offset_y + py


def save_preview_images(
    slide_path: Path,
    thumb: Image.Image,
    patch: Image.Image,
    full_w: int,
    full_h: int,
    patch_x: int,
    patch_y: int,
    patch_size: int,
    out_root: Path,
    offset_x: int = 0,
    offset_y: int = 0,
) -> Path:
    dataset = detect_dataset_name(slide_path)
    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = slide_path.stem
    thumb_path = out_dir / f"{stem}_thumbnail.png"
    patch_path = out_dir / f"{stem}_patch_{patch_size}.png"
    overview_path = out_dir / f"{stem}_overview.png"

    thumb.save(thumb_path)
    patch.save(patch_path)

    # Figura comparativa: lâmina inteira com retângulo vermelho + patch em alta resolução
    tw, th = thumb.size
    rel_x = (patch_x - offset_x) * (tw / max(full_w, 1))
    rel_y = (patch_y - offset_y) * (th / max(full_h, 1))
    rel_w = max(8.0, patch_size * (tw / max(full_w, 1)))
    rel_h = max(8.0, patch_size * (th / max(full_h, 1)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].imshow(thumb)
    rect = patches.Rectangle(
        (rel_x, rel_y), rel_w, rel_h, linewidth=2, edgecolor="red", facecolor="none"
    )
    axes[0].add_patch(rect)
    axes[0].set_title(f"Lâmina inteira ({full_w} x {full_h} px)\nRetângulo = local do patch")
    axes[0].axis("off")

    axes[1].imshow(patch)
    axes[1].set_title(f"Patch {patch_size}x{patch_size} px (Nível 0 - zoom máximo)\nPosição: ({patch_x}, {patch_y})")
    axes[1].axis("off")

    fig.suptitle(f"[{dataset.upper()}] {slide_path.name}", fontsize=11)
    plt.tight_layout()
    fig.savefig(overview_path, dpi=150)
    plt.close(fig)

    print(f"  Imagens salvas em: {out_dir}/")
    print(f"    - Thumbnail: {thumb_path.name}")
    print(f"    - Patch:     {patch_path.name}")
    print(f"    - Overview:  {overview_path.name}")
    return overview_path


def inspect_openslide(path: Path, save_images: bool, out_root: Path, patch_size: int) -> None:
    import openslide

    with openslide.OpenSlide(str(path)) as slide:
        w, h = slide.dimensions
        print("  Leitor:       OpenSlide")
        print(f"  Dimensões L0: {w} x {h} px")
        print(f"  Níveis zoom:  {slide.level_count}")
        for level in range(slide.level_count):
            lw, lh = slide.level_dimensions[level]
            ds = slide.level_downsamples[level]
            print(f"    - Nível {level}: {lw} x {lh} px (downsample {ds:.2f}x)")

        mpp_x = slide.properties.get("openslide.mpp-x")
        mpp_y = slide.properties.get("openslide.mpp-y")
        vendor = slide.properties.get("openslide.vendor", "desconhecido")
        objective = slide.properties.get("openslide.objective-power", "N/A")
        print(f"  Vendor:       {vendor} | Objetiva: {objective}x")
        if mpp_x and mpp_y:
            print(f"  MPP (um/px):  {float(mpp_x):.4f} x {float(mpp_y):.4f}")
        else:
            print("  MPP (um/px):  não informado nos metadados")

        if save_images:
            thumb = slide.get_thumbnail((1024, 1024)).convert("RGB")
            px, py = find_tissue_patch_origin(np.array(thumb), w, h, patch_size=patch_size)
            patch = slide.read_region((px, py), 0, (patch_size, patch_size)).convert("RGB")
            save_preview_images(path, thumb, patch, w, h, px, py, patch_size, out_root)


def inspect_tifffile_fallback(path: Path) -> None:
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        print("  Leitor:       tifffile (fallback)")
        print(f"  Páginas/Níveis: {len(tif.pages)}")
        for i, page in enumerate(tif.pages):
            print(f"    - Página {i}: shape={page.shape}, dtype={page.dtype}")


def czi_array_to_rgb(arr: np.ndarray, is_bgr: bool) -> Image.Image:
    if arr.ndim == 3 and arr.shape[2] == 3 and is_bgr:
        arr = arr[:, :, ::-1]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def inspect_czi(path: Path, save_images: bool, out_root: Path, patch_size: int) -> None:
    from pylibCZIrw import czi as pyczi

    with pyczi.open_czi(str(path)) as czidoc:
        bbox = czidoc.total_bounding_box
        x_min, x_max = bbox.get("X", (0, 0))
        y_min, y_max = bbox.get("Y", (0, 0))
        w = x_max - x_min
        h = y_max - y_min
        pixel_type = str(czidoc.get_channel_pixel_type(0))
        is_bgr = "bgr" in pixel_type.lower()

        print("  Leitor:       pylibCZIrw")
        print(f"  Dimensões L0: {w} x {h} px (pixel_type={pixel_type})")
        print(f"  Bounding box: {bbox}")
        scenes = czidoc.scenes_bounding_rectangle
        print(f"  Cenas (S):    {len(scenes)}")
        for scene_id, rect in scenes.items():
            print(f"    - Cena {scene_id}: x={rect.x}, y={rect.y}, w={rect.w}, h={rect.h}")

        # Extrai escala (metros/px -> micrômetros/px) do XML de metadados
        try:
            meta = czidoc.metadata
            scaling = (
                meta.get("ImageDocument", {})
                .get("Metadata", {})
                .get("Scaling", {})
                .get("Items", {})
                .get("Distance", [])
            )
            if isinstance(scaling, dict):
                scaling = [scaling]
            mpp = {}
            for item in scaling:
                axis = item.get("@Id")
                val = item.get("Value")
                if axis in ("X", "Y") and val is not None:
                    mpp[axis] = float(val) * 1e6
            if mpp:
                print(f"  MPP (um/px):  X={mpp.get('X', 0):.4f}, Y={mpp.get('Y', 0):.4f}")
        except Exception as exc:
            print(f"  Metadados XML: não foi possível extrair MPP ({exc})")

        if save_images:
            zoom = min(1.0, 1024.0 / max(w, h, 1))
            thumb_arr = czidoc.read(roi=(x_min, y_min, w, h), zoom=zoom)
            thumb = czi_array_to_rgb(thumb_arr, is_bgr=is_bgr)
            px, py = find_tissue_patch_origin(
                np.array(thumb), w, h, patch_size=patch_size, offset_x=x_min, offset_y=y_min
            )
            patch_arr = czidoc.read(roi=(px, py, patch_size, patch_size), zoom=1.0)
            patch = czi_array_to_rgb(patch_arr, is_bgr=is_bgr)
            save_preview_images(
                path, thumb, patch, w, h, px, py, patch_size, out_root, offset_x=x_min, offset_y=y_min
            )


def lookup_panda_label(path: Path) -> None:
    for candidate in (path.parent / "train.csv", path.parent.parent / "train.csv"):
        if not candidate.exists():
            continue
        try:
            df = pd.read_csv(candidate)
            if "image_id" not in df.columns:
                continue
            row = df.loc[df["image_id"] == path.stem]
            if not row.empty:
                print(f"  Label PANDA:  {row.iloc[0].to_dict()}")
                return
        except Exception:
            pass


def inspect_file(path: Path, save_images: bool, out_root: Path, patch_size: int) -> None:
    ext = path.suffix.lower()
    print("=" * 72)
    print(f"Arquivo: {path} ({format_mb(path)})")

    if ext == ".czi":
        inspect_czi(path, save_images=save_images, out_root=out_root, patch_size=patch_size)
    elif ext in {".svs", ".tif", ".tiff"}:
        try:
            inspect_openslide(path, save_images=save_images, out_root=out_root, patch_size=patch_size)
        except Exception as exc:
            print(f"  Aviso OpenSlide falhou ({exc}); tentando tifffile...")
            inspect_tifffile_fallback(path)
    else:
        print(f"  Formato não suportado: {ext}")

    lookup_panda_label(path)


def collect_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(
        p for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspeciona dimensões, níveis da pirâmide, metadados e gera previews de WSIs."
    )
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path("data"),
        help="Arquivo WSI ou pasta com arquivos WSI (padrão: data/)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("images"),
        help="Pasta de saída das imagens de exemplo (padrão: images/)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=512,
        help="Tamanho do patch em pixels no nível 0 (padrão: 512)",
    )
    parser.add_argument(
        "--all-images",
        action="store_true",
        help="Gera imagens de preview para todas as lâminas (por padrão gera 1 exemplo por dataset)",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Apenas imprime os metadados, sem salvar imagens",
    )
    args = parser.parse_args()

    if not args.path.exists():
        raise SystemExit(f"Caminho não encontrado: {args.path}")

    files = collect_files(args.path)
    if not files:
        print(f"Nenhuma WSI ({', '.join(sorted(SUPPORTED_EXTS))}) encontrada em: {args.path}")
        return

    seen_datasets: set[str] = set()
    for file_path in files:
        dataset = detect_dataset_name(file_path)
        should_save = False
        if not args.no_images:
            if args.all_images or dataset not in seen_datasets:
                should_save = True
                seen_datasets.add(dataset)
        inspect_file(file_path, save_images=should_save, out_root=args.out_dir, patch_size=args.patch_size)


if __name__ == "__main__":
    main()
