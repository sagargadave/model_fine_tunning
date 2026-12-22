"""Build a DINOv2 visual recognition & similarity-search embedding index.

Produces L2-normalized embeddings, optional FAISS FlatIP index, metadata JSON,
and retrieval evaluation metrics (Recall@1, Recall@5, Recall@10).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from visionforge.eval.metrics import retrieval_recall_at_k
from visionforge.utils.config import load_yaml
from visionforge.utils.logging_utils import get_logger
from visionforge.utils.seed import seed_everything

logger = get_logger("visionforge.training.embedding_index")


def _extract_dinov2_embeddings(
    image_dir: Path,
    backbone: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    use_fp16: bool,
) -> Tuple[np.ndarray, List[str], List[Dict[str, str]]]:
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    ds = datasets.ImageFolder(str(image_dir), transform=tfm)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = AutoModel.from_pretrained(backbone).to(device).eval()
    vecs: List[np.ndarray] = []
    labels: List[str] = []
    items: List[Dict[str, str]] = []

    idx = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16 and device == "cuda"):
                outputs = model(pixel_values=images)
                cls_emb = outputs.last_hidden_state[:, 0, :].float()
                cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=1)
            vecs.append(cls_emb.cpu().numpy().astype(np.float32))
            for t in targets.tolist():
                path_str, _ = ds.samples[idx]
                cls_name = ds.classes[t]
                labels.append(cls_name)
                items.append({"id": f"item_{idx:06d}", "label": cls_name, "path": path_str})
                idx += 1

    matrix = np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 384), dtype=np.float32)
    return matrix, labels, items


def build_index(cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    seed_everything(int(cfg.get("seed", 42)))
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    index_cfg = cfg["index"]

    if dry_run:
        summary = {
            "status": "dry_run_ok",
            "task": "visual_recognition",
            "backbone": model_cfg["backbone"],
            "gallery_dir": data_cfg["gallery_dir"],
            "output_dir": index_cfg["output_dir"],
        }
        logger.info("DRY RUN: %s", json.dumps(summary))
        return summary

    out_dir = Path(index_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    g_emb, g_labels, g_items = _extract_dinov2_embeddings(
        Path(data_cfg["gallery_dir"]),
        model_cfg["backbone"],
        int(model_cfg.get("image_size", 224)),
        int(data_cfg.get("batch_size", 64)),
        int(data_cfg.get("num_workers", 4)),
        bool(model_cfg.get("use_fp16", True)),
    )

    np.save(out_dir / "embeddings.npy", g_emb)
    (out_dir / "metadata.json").write_text(
        json.dumps({"backbone": model_cfg["backbone"], "dim": int(g_emb.shape[1]), "items": g_items}, indent=2),
        encoding="utf-8",
    )

    faiss_saved = False
    try:
        import faiss

        faiss_index = faiss.IndexFlatIP(g_emb.shape[1])
        faiss_index.add(g_emb)
        faiss.write_index(faiss_index, str(out_dir / "index.faiss"))
        faiss_saved = True
    except ImportError:
        logger.warning("faiss not installed; saved NumPy cosine matrix instead.")

    metrics: Dict[str, float] = {}
    query_dir = Path(data_cfg.get("query_dir", ""))
    if query_dir.exists():
        q_emb, q_labels, _ = _extract_dinov2_embeddings(
            query_dir,
            model_cfg["backbone"],
            int(model_cfg.get("image_size", 224)),
            int(data_cfg.get("batch_size", 64)),
            int(data_cfg.get("num_workers", 4)),
            bool(model_cfg.get("use_fp16", True)),
        )
        metrics = retrieval_recall_at_k(q_emb, q_labels, g_emb, g_labels, ks=index_cfg.get("top_k", [1, 5, 10]))

    summary = {
        "backbone": model_cfg["backbone"],
        "gallery_count": len(g_items),
        "embedding_dim": int(g_emb.shape[1]) if g_emb.size else 0,
        "faiss_index_saved": faiss_saved,
        "retrieval_metrics": metrics,
        "output_dir": str(out_dir),
    }
    (out_dir / "index_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Embedding index complete: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DINOv2 visual recognition embedding index.")
    parser.add_argument("--config", default="configs/embedding_index.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    build_index(load_yaml(args.config), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
