"""
Visual Agent (Agent 1) - BiomedCLIP.
Retrieves similar chest X-rays by image embedding.
Validates that input image is a chest X-ray before processing.
Import ONLY from config and shared.data_format.
"""
import os
import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image

import config
from shared.data_format import VisualOutput
from shared.image_validator import validate_chest_xray, NonChestImageError

MODEL_HF = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class VisualAgent:
    def __init__(self):
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        from open_clip import create_model_from_pretrained
        self.model, self.preprocess = create_model_from_pretrained(MODEL_HF)
        self.model = self.model.to(device).eval()
        self.model_name = "BiomedCLIP"

        if not os.path.exists(config.IMG_INDEX_PATH):
            raise FileNotFoundError("Run: python -m agent1_visual.build_index")

        self.index = faiss.read_index(config.IMG_INDEX_PATH)
        self.paths = np.load(config.IMG_PATHS_NPY, allow_pickle=True)
        self.df = pd.read_csv(config.INDEX_CSV)

        print(
            f"Visual Agent ready (BiomedCLIP). "
            f"{self.index.ntotal} images indexed."
        )

    def _embed_image(self, image_path: str) -> np.ndarray:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        img = Image.open(image_path).convert("RGB")
        tensor = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model.encode_image(tensor)
        return emb.cpu().numpy().astype("float32").squeeze()

    def _get_report_for_image(self, img_path: str) -> str:
        image_id = os.path.basename(img_path).replace(".png", "")
        row = self.df[self.df["image_id"] == image_id]
        if len(row) == 0:
            return ""
        val = row["findings"].values[0]
        if val != val:  # NaN check: NaN != NaN is True
            return ""
        return str(val).strip()

    def run(self, image_path: str) -> VisualOutput:
        emb = self._embed_image(image_path)
        q = np.array([emb]).astype("float32")
        faiss.normalize_L2(q)

        scores, indices = self.index.search(q, config.TOP_K_VISUAL)
        retrieval_scores = scores[0].tolist()

        # ------------------------------------------------------------------ #
        #  CHEST X-RAY VALIDATION                                             #
        #  BiomedCLIP was trained on chest X-rays; similar images score high  #
        #  (~0.96). Unrelated images (brain MRI, photos, etc.) score low      #
        #  (~0.42). We reject anything below 0.60 — a wide safety margin.    #
        # ------------------------------------------------------------------ #
        validate_chest_xray(retrieval_scores, top_k=3)  # raises NonChestImageError if not chest

        similar_paths = [str(self.paths[i]) for i in indices[0]]
        similar_reports = [self._get_report_for_image(p) for p in similar_paths]
        image_ids = [os.path.basename(p).replace(".png", "") for p in similar_paths]

        findings = []
        for r in similar_reports:
            if r and isinstance(r, str) and len(r) > 0:
                for s in r.split("."):
                    if len(s.strip()) > 20:
                        findings.append(s.strip())
        # dict.fromkeys: dedupe in retrieval order. list(set()) order depends
        # on PYTHONHASHSEED, so [:10] picked different findings each process.
        findings = list(dict.fromkeys(findings))[:10]

        for i, (img_id, score) in enumerate(zip(image_ids, retrieval_scores)):
            print(f"  Rank {i + 1}: {img_id} (score={score:.4f})")

        return VisualOutput(
            retrieved_reports=similar_reports,
            retrieved_image_ids=image_ids,
            findings=findings,
            embedding_dim=emb.shape[0],
            retrieval_scores=retrieval_scores,
        )