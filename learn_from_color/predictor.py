import json
from io import BytesIO

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer, SiglipTextModel

MODEL_ID = "shenbax/learn-from-color"
MODEL_REVISION = "v1.0"


def prompt_vectors(prompts, config, bank, encoder_dir):
    lookup = dict(zip(config["prompts"], bank))
    missing = [p for p in prompts if p not in lookup]
    if missing:
        source = encoder_dir or snapshot_download(
            config["text_encoder"],
            revision=config["text_revision"],
            allow_patterns=list(config["encoder_contract"]["sha256"]),
        )
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        encoder = SiglipTextModel.from_pretrained(source, local_files_only=True).eval()
        template = config["encoder_contract"]["template"]
        phrases = [template.format(p.lower()) for p in missing]
        if max(map(len, tokenizer(phrases).input_ids)) > 64:
            raise ValueError("Prompts must fit the model's 64-token context")
        tokens = tokenizer(
            phrases, padding="max_length", max_length=64, return_tensors="pt"
        )
        with torch.inference_mode():
            vectors = torch.nn.functional.normalize(
                encoder(input_ids=tokens.input_ids).pooler_output.float(), dim=-1
            )
        lookup.update(zip(missing, vectors))
    return torch.stack([lookup[p] for p in prompts])


class Predictor:
    def __init__(self, prompts, threshold, model_path=None, text_encoder=None):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Inference requires a CUDA GPU with bfloat16 support")
        self.prompts = [p.strip() for p in prompts]
        if (
            not all(self.prompts)
            or not self.prompts
            or len(set(self.prompts)) != len(self.prompts)
        ):
            raise ValueError("Use distinct, nonempty prompts")
        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between 0 and 1")
        self.threshold = threshold
        path = model_path or hf_hub_download(
            MODEL_ID, "learn-from-color.pt", revision=MODEL_REVISION
        )
        extra = {"model.json": "", "prompts.npy": ""}
        torch._C._jit_set_autocast_mode(False)
        self.model = torch.jit.load(
            str(path), map_location="cuda:0", _extra_files=extra
        ).eval()
        config = json.loads(extra["model.json"])
        bank = torch.from_numpy(
            np.load(BytesIO(extra["prompts.npy"]), allow_pickle=False)
        )
        self.embeddings = prompt_vectors(
            self.prompts, config, bank, text_encoder
        ).cuda()
        self.fov, self.height = config["fov"], config["height"]

    @torch.inference_mode()
    def predict(self, scan):
        native = scan["measurements"]
        angles = scan["elevations"]
        x, theta, phi = [
            torch.as_tensor(a, device="cuda")
            for a in (native, angles, scan["azimuths"])
        ]
        if native.shape != (len(angles), 1024, 3) or len(angles) < 4:
            raise ValueError(
                "Expected at least four physical beams and 1024 aligned columns"
            )
        with torch.jit.optimized_execution(False):
            scores, supported = self.model(x, theta, phi, self.embeddings)
        support = supported.cpu().numpy()
        lo, hi = np.deg2rad(self.fov)
        rows = np.clip(
            np.floor((hi - angles) * self.height / (hi - lo)).astype(int),
            0,
            self.height - 1,
        )
        valid = (native[..., 2] > 0) & ((angles >= lo) & (angles <= hi))[:, None]
        np.logical_or.at(support, rows, valid)
        scores = scores.cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite model output")
        return scores, (scores >= self.threshold) & support[None]
