"""Treinamento de Gated Attention-based MIL (ABMIL) para predição de TP53 + Heatmap.

- Split rigoroso por paciente (StratifiedGroupKFold) — nunca mistura lâminas
  do mesmo paciente entre treino e validação.
- Loss balanceada (BCEWithLogitsLoss com pos_weight) para lidar com 35%/65%.
- Salva os pesos do melhor modelo por fold em models/<run_name>/
- Gera heatmaps de atenção sobre as lâminas de validação em images/ucec/heatmaps/

Uso (teste rápido no ThinkPad com os 6 .pt de exemplo):
    .venv/bin/python src/train_mil.py --model resnet50 --epochs 5 --folds 3

Uso completo na DGX (529 lâminas com Phikon-v2):
    python src/train_mil.py --model phikon-v2 --epochs 30 --folds 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm


class GatedABMIL(nn.Module):
    """Gated Attention-based MIL (Ilse et al., ICML 2018)."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 256,
        attn_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attn_v = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [N_patches, embed_dim]
        h = self.proj(x)  # [N, hidden_dim]
        attn_logits = self.attn_w(self.attn_v(h) * self.attn_u(h)).squeeze(-1)  # [N]
        attn_weights = torch.softmax(attn_logits, dim=0)  # [N], soma = 1
        bag_repr = torch.sum(attn_weights.unsqueeze(-1) * h, dim=0)  # [hidden_dim]
        logit = self.classifier(bag_repr).squeeze(-1)  # escalar
        return logit, attn_weights


def load_slide_thumb(slide_name: str, slides_dir: Path, thumbs_dir: Path) -> tuple[np.ndarray, int, int] | None:
    stem = Path(slide_name).stem
    slide_path = slides_dir / slide_name
    if slide_path.exists():
        import openslide

        with openslide.OpenSlide(str(slide_path)) as slide:
            w, h = slide.dimensions
            thumb = np.array(slide.get_thumbnail((1024, 1024)).convert("RGB"))
            return thumb, w, h

    thumb_path = thumbs_dir / f"{stem}_thumb.png"
    if thumb_path.exists():
        thumb = np.array(Image.open(thumb_path).convert("RGB"))
        return thumb, thumb.shape[1], thumb.shape[0]
    return None


def save_attention_heatmap(
    slide_name: str,
    pt_path: Path,
    attn_weights: np.ndarray,
    prob: float,
    label: int,
    slides_dir: Path,
    thumbs_dir: Path,
    out_dir: Path,
) -> Path | None:
    loaded = load_slide_thumb(slide_name, slides_dir, thumbs_dir)
    if loaded is None:
        return None
    thumb, full_w, full_h = loaded
    th, tw = thumb.shape[:2]

    data = torch.load(pt_path, map_location="cpu", weights_only=False)
    coords = data["coords"].numpy()
    read_size = int(data["read_size"])

    # Normaliza pesos de atenção usando percentis (5% a 95%) para contraste visual limpo
    lo, hi = np.percentile(attn_weights, 5), np.percentile(attn_weights, 95)
    norm_w = np.clip((attn_weights - lo) / max(hi - lo, 1e-8), 0.0, 1.0)

    heatmap = np.zeros((th, tw), dtype=np.float32)
    mask = np.zeros((th, tw), dtype=np.float32)
    sx, sy = tw / max(full_w, 1), th / max(full_h, 1)

    for (x, y), val in zip(coords, norm_w):
        x0 = max(0, int(x * sx))
        y0 = max(0, int(y * sy))
        x1 = min(tw, max(x0 + 1, int((x + read_size) * sx)))
        y1 = min(th, max(y0 + 1, int((y + read_size) * sy)))
        heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], val)
        mask[y0:y1, x0:x1] = 1.0

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(slide_name).stem}_heatmap.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].imshow(thumb)
    axes[0].set_title(f"Lâmina original\nLabel real TP53 = {label}")
    axes[0].axis("off")

    axes[1].imshow(thumb)
    rgba = plt.cm.jet(heatmap)
    rgba[..., 3] = mask * 0.45  # Transparência só onde há patches de tecido
    axes[1].imshow(rgba)
    axes[1].set_title(f"Heatmap de Atenção MIL\nProb. TP53 Mutado = {prob:.2%}")
    axes[1].axis("off")

    fig.suptitle(slide_name, fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics


def train_fold(
    fold_idx: int,
    n_splits: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cache: dict[str, torch.Tensor],
    embed_dim: int,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    save_path: Path,
) -> tuple[dict, list[tuple[int, float, np.ndarray]]]:
    model = GatedABMIL(embed_dim=embed_dim).to(device)

    n_pos = max(1, int((train_df["tp53_mutated"] == 1).sum()))
    n_neg = max(1, int((train_df["tp53_mutated"] == 0).sum()))
    pos_weight = torch.tensor(n_neg / n_pos, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_score = -1.0
    best_metrics = {}
    best_preds: list[tuple[int, float, np.ndarray]] = []

    pbar = tqdm(range(1, epochs + 1), desc=f"Fold {fold_idx}/{n_splits}", leave=True)
    for epoch in pbar:
        model.train()
        train_shuffled = train_df.sample(frac=1.0, random_state=epoch)
        running_loss = 0.0
        for _, row in train_shuffled.iterrows():
            feats = feature_cache[row["file_name"]].to(device, dtype=torch.float32, non_blocking=True)
            label = torch.tensor(float(row["tp53_mutated"]), device=device)

            optimizer.zero_grad()
            logit, _ = model(feats)
            loss = criterion(logit, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item())

        scheduler.step()
        avg_loss = running_loss / max(len(train_shuffled), 1)

        # Avaliação no fold de validação
        model.eval()
        val_probs, val_labels, fold_preds = [], [], []
        with torch.inference_mode():
            for idx, row in val_df.iterrows():
                feats = feature_cache[row["file_name"]].to(device, dtype=torch.float32, non_blocking=True)
                logit, attn = model(feats)
                prob = float(torch.sigmoid(logit).item())
                val_probs.append(prob)
                val_labels.append(int(row["tp53_mutated"]))
                fold_preds.append((idx, prob, attn.cpu().numpy()))

        metrics = compute_metrics(np.array(val_labels), np.array(val_probs))
        score = metrics["roc_auc"] if not np.isnan(metrics["roc_auc"]) else metrics["f1"]
        if score >= best_score:
            best_score = score
            best_metrics = metrics
            best_preds = fold_preds
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state_dict": model.state_dict(), "embed_dim": embed_dim, "metrics": metrics},
                save_path,
            )

        pbar.set_postfix(
            loss=f"{avg_loss:.3f}",
            val_auc=f"{metrics['roc_auc']:.3f}",
            best_auc=f"{best_score:.3f}",
        )

    return best_metrics, best_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina GatedABMIL para TP53 no TCGA-UCEC.")
    parser.add_argument("--model", type=str, default="phikon-v2", help="Pasta de embeddings (ex: phikon-v2, resnet50)")
    parser.add_argument("--metadata", type=Path, default=Path("data/ucec/tcga_ucec_tp53_metadata.csv"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-heatmaps", type=int, default=6, help="Máximo de heatmaps PNG gerados")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    emb_dir = Path("data/ucec/embeddings") / args.model
    if not emb_dir.exists():
        raise SystemExit(f"Pasta de embeddings não encontrada: {emb_dir}")

    df_meta = pd.read_csv(args.metadata)
    df_meta["pt_path"] = df_meta["file_name"].apply(lambda f: emb_dir / f"{Path(f).stem}.pt")
    df = df_meta[df_meta["pt_path"].apply(lambda p: p.exists())].reset_index(drop=True)

    if len(df) < 4:
        raise SystemExit(f"Poucos arquivos .pt encontrados ({len(df)}) em {emb_dir}. Extraia mais lâminas primeiro.")

    sample_data = torch.load(df.loc[0, "pt_path"], map_location="cpu", weights_only=False)
    embed_dim = int(sample_data["features"].shape[1])

    # Ajusta número de folds se houver poucos pacientes (ex: teste rápido com 6 lâminas)
    pat_counts = df.drop_duplicates("patient_id")["tp53_mutated"].value_counts()
    n_splits = min(args.folds, int(pat_counts.min()))
    if n_splits < 2:
        raise SystemExit("É preciso pelo menos 2 pacientes de cada classe para rodar cross-validation.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device} | Embeddings: {args.model} (dim={embed_dim})")
    print(f"Lâminas disponíveis: {len(df)} | Pacientes únicos: {df['patient_id'].nunique()} | Folds: {n_splits}")

    # Carrega todos os embeddings 1 única vez na RAM em float16 (evita reler NFS a cada época)
    feature_cache: dict[str, torch.Tensor] = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Carregando .pt na RAM"):
        data = torch.load(row["pt_path"], map_location="cpu", weights_only=False)
        feature_cache[row["file_name"]] = data["features"].to(torch.float16)

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(df), dtype=np.float32)
    oof_attns: dict[int, tuple[float, np.ndarray]] = {}
    models_dir = Path("models") / f"ucec_{args.model}"

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(df, df["tp53_mutated"], df["patient_id"]), start=1):
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx]
        metrics, fold_preds = train_fold(
            fold_idx=fold,
            n_splits=n_splits,
            train_df=tr_df,
            val_df=va_df,
            feature_cache=feature_cache,
            embed_dim=embed_dim,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            save_path=models_dir / f"fold_{fold}.pt",
        )
        for orig_idx, prob, attn in fold_preds:
            oof_probs[orig_idx] = prob
            oof_attns[orig_idx] = (prob, attn)
        print(
            f"Fold {fold}/{n_splits} | ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"F1: {metrics['f1']:.4f} | P: {metrics['precision']:.4f} | R: {metrics['recall']:.4f}"
        )

    oof_metrics = compute_metrics(df["tp53_mutated"].to_numpy(), oof_probs)
    print("\n" + "=" * 68)
    print(f"MÉTRICAS GERAIS (Out-Of-Fold) — {len(df)} lâminas ({args.model})")
    print("=" * 68)
    print(
        f"ROC-AUC: {oof_metrics['roc_auc']:.4f} | PR-AUC: {oof_metrics['pr_auc']:.4f} | "
        f"F1: {oof_metrics['f1']:.4f} | Precision: {oof_metrics['precision']:.4f} | Recall: {oof_metrics['recall']:.4f}"
    )

    # Salva previsões OOF e gera heatmaps de exemplo
    df["oof_prob_tp53"] = oof_probs
    preds_csv = models_dir / "oof_predictions.csv"
    df[["patient_id", "file_name", "tp53_mutated", "oof_prob_tp53"]].to_csv(preds_csv, index=False)
    print(f"Previsões salvas em: {preds_csv}")

    heatmaps_dir = Path("images/ucec/heatmaps")
    saved_hm = 0
    for idx, (prob, attn) in oof_attns.items():
        if saved_hm >= args.max_heatmaps:
            break
        row = df.loc[idx]
        hm_path = save_attention_heatmap(
            slide_name=row["file_name"],
            pt_path=row["pt_path"],
            attn_weights=attn,
            prob=prob,
            label=int(row["tp53_mutated"]),
            slides_dir=Path("data/ucec/slides"),
            thumbs_dir=Path("data/ucec/thumbnails"),
            out_dir=heatmaps_dir,
        )
        if hm_path is not None:
            saved_hm += 1
    print(f"Heatmaps gerados ({saved_hm}): {heatmaps_dir}/")


if __name__ == "__main__":
    main()
