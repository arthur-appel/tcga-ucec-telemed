"""Extração de embeddings de patches WSI usando modelos pré-treinados.

Lê as coordenadas geradas por src/tiling.py (tiling_summary.csv) e salva um
arquivo .pt por lâmina contendo:
    - features:   Tensor [N, D] (embeddings de cada patch)
    - coords:     Tensor [N, 2] (coordenadas x, y no nível 0)
    - read_size:  int (tamanho lido no nível 0 antes do resize para patch_size)
    - patch_size: int (padrão 224)
    - slide_mpp:  float
    - model:      str
    - slide_name: str

Modelos suportados (--model):
    - phikon     : owkin/phikon (ViT-Base, 768-d, aberto no HuggingFace, pré-treinado em H&E)
    - phikon-v2  : owkin/phikon-v2 (ViT-Large, 1024-d, aberto no HuggingFace, pré-treinado em H&E)
    - uni        : MahmoodLab/uni (ViT-Large, 1024-d, requer HF_TOKEN com acesso aprovado)
    - resnet50   : ResNet-50 ImageNet (2048-d, baseline rápido para teste em CPU)

Uso:
    # Teste rápido no ThinkPad (CPU):
    .venv/bin/python src/extract_embeddings.py data/ucec/slides/ --model resnet50 --max-patches 64

    # Extração completa na DGX (GPU):
    python src/extract_embeddings.py data/ucec/slides/ --model phikon-v2 --batch-size 128 --num-workers 4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import openslide
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def detect_dataset_name(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for name in ("ucec", "surgen", "tcga", "panda", "camelyon", "cptac"):
        if name in parts:
            return name
    return "other"


class SlidePatchDataset(Dataset):
    """Lê patches sob demanda direto do arquivo .svs/.tiff usando as coordenadas do tiling."""

    def __init__(
        self,
        slide_path: Path,
        coords: list[tuple[int, int]],
        read_size: int,
        patch_size: int,
        transform: transforms.Compose,
    ) -> None:
        self.slide_path = str(slide_path)
        self.coords = coords
        self.read_size = read_size
        self.patch_size = patch_size
        self.transform = transform
        self._slide: openslide.OpenSlide | None = None

    def _get_slide(self) -> openslide.OpenSlide:
        # Abre uma instância do OpenSlide por worker (evita conflito com num_workers > 0)
        if self._slide is None:
            self._slide = openslide.OpenSlide(self.slide_path)
        return self._slide

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int) -> torch.Tensor:
        x, y = self.coords[idx]
        slide = self._get_slide()
        img = slide.read_region((x, y), 0, (self.read_size, self.read_size)).convert("RGB")
        if self.read_size != self.patch_size:
            img = img.resize((self.patch_size, self.patch_size), Image.Resampling.BILINEAR)
        return self.transform(img)


class HFVisionEncoder(nn.Module):
    """Wrapper fino para modelos ViT de patologia no HuggingFace (Phikon / Phikon-v2)."""

    def __init__(self, repo_id: str) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(repo_id)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=x)
        # Token [CLS] (primeiro token da última camada oculta)
        return out.last_hidden_state[:, 0, :]


def build_extractor(
    model_name: str, device: torch.device, random_init: bool = False
) -> tuple[nn.Module, int]:
    name = model_name.lower()

    if name == "resnet50":
        weights = None if random_init else models.ResNet50_Weights.DEFAULT
        net = models.resnet50(weights=weights)
        embed_dim = net.fc.in_features
        net.fc = nn.Identity()  # Remove a última camada de classificação para retornar o embedding
        return net.to(device).eval(), embed_dim

    if name == "phikon":
        net = HFVisionEncoder("owkin/phikon")
        return net.to(device).eval(), 768

    if name == "phikon-v2":
        net = HFVisionEncoder("owkin/phikon-v2")
        return net.to(device).eval(), 1024

    if name == "uni":
        import timm

        net = timm.create_model(
            "hf-hub:MahmoodLab/uni",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )
        return net.to(device).eval(), 1024

    raise ValueError(f"Modelo não suportado: {model_name}. Use: resnet50, phikon, phikon-v2 ou uni.")


@torch.inference_mode()
def extract_slide_embeddings(
    slide_path: Path,
    tiles_csv: Path,
    out_pt: Path,
    model: nn.Module,
    model_name: str,
    read_size: int,
    patch_size: int,
    slide_mpp: float,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
    max_patches: int = 0,
) -> dict:
    df_tiles = pd.read_csv(tiles_csv)
    if max_patches > 0 and len(df_tiles) > max_patches:
        df_tiles = df_tiles.iloc[:max_patches].copy()

    coords = list(zip(df_tiles["x"].astype(int), df_tiles["y"].astype(int)))
    if not coords:
        raise ValueError(f"Nenhum patch encontrado em {tiles_csv}")

    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    dataset = SlidePatchDataset(
        slide_path=slide_path,
        coords=coords,
        read_size=read_size,
        patch_size=patch_size,
        transform=tf,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    feats_list = []
    use_amp = device.type == "cuda"
    for batch in tqdm(loader, desc=slide_path.name[:24], leave=False):
        batch = batch.to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast("cuda"):
                feats = model(batch)
        else:
            feats = model(batch)
        feats_list.append(feats.float().cpu())

    features = torch.cat(feats_list, dim=0)
    payload = {
        "features": features,
        "coords": torch.tensor(coords, dtype=torch.int64),
        "read_size": int(read_size),
        "patch_size": int(patch_size),
        "slide_mpp": float(slide_mpp),
        "model": model_name,
        "slide_name": slide_path.name,
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_pt)
    return {
        "slide_name": slide_path.name,
        "shape": tuple(features.shape),
        "out_pt": str(out_pt),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrai embeddings de patches WSI e salva em .pt")
    parser.add_argument("slides_dir", type=Path, help="Pasta com as lâminas .svs/.tiff")
    parser.add_argument(
        "--model",
        type=str,
        default="phikon-v2",
        choices=["resnet50", "phikon", "phikon-v2", "uni"],
        help="Extrator de embeddings (padrão: phikon-v2)",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size da inferência (padrão: 64)")
    parser.add_argument("--num-workers", type=int, default=0, help="Workers do DataLoader (na DGX use 4)")
    parser.add_argument(
        "--max-patches",
        type=int,
        default=0,
        help="Limita patches por lâmina (apenas para teste rápido na CPU; 0 = todos)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reprocessa .pt mesmo se já existir")
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Usa pesos aleatórios (apenas para teste rápido offline do pipeline com resnet50)",
    )
    args = parser.parse_args()

    dataset = detect_dataset_name(args.slides_dir)
    tiles_dir = Path("data") / dataset / "tiles"
    summary_csv = tiles_dir / "tiling_summary.csv"
    if not summary_csv.exists():
        raise SystemExit(
            f"Arquivo {summary_csv} não encontrado. Rode primeiro: python src/tiling.py {args.slides_dir}"
        )

    df_sum = pd.read_csv(summary_csv)
    out_dir = Path("data") / dataset / "embeddings" / args.model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device} | Extrator: {args.model}")
    model, embed_dim = build_extractor(args.model, device, random_init=args.random_init)
    print(f"Modelo carregado (dimensão do embedding = {embed_dim}).")

    for _, row in df_sum.iterrows():
        slide_path = args.slides_dir / row["slide_name"]
        if not slide_path.exists():
            print(f"[PULANDO] Lâmina não encontrada em {slide_path}")
            continue

        out_pt = out_dir / f"{slide_path.stem}.pt"
        if out_pt.exists() and not args.overwrite:
            print(f"[JÁ EXISTE] {out_pt.name}")
            continue

        info = extract_slide_embeddings(
            slide_path=slide_path,
            tiles_csv=Path(row["tiles_csv"]),
            out_pt=out_pt,
            model=model,
            model_name=args.model,
            read_size=int(row["read_size_l0"]),
            patch_size=int(row["patch_size_out"]),
            slide_mpp=float(row["slide_mpp"]),
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_patches=args.max_patches,
        )
        size_mb = out_pt.stat().st_size / (1024 * 1024)
        print(f"[OK] {info['slide_name'][:25]}... | shape={info['shape']} | {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
