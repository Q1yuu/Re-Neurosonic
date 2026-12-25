
import tempfile

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .metrics import frechet_distance


def validate_audio(audio):

    if audio.ndim != 2:
        raise ValueError(
            "Expected audio shape (B, T)"
        )

    if len(audio) == 0:
        raise ValueError("Empty audio batch")

    if not torch.isfinite(audio).all():
        raise ValueError("Non-finite audio")

    return (
        audio.detach()
        .float()
        .cpu()
    )


class VGGishEvaluator:

    def __init__(self):

        from frechet_audio_distance import (
            FrechetAudioDistance
        )

        self.encoder = FrechetAudioDistance(
            model_name="vggish",
            sample_rate=16000,
            use_pca=False,
            use_activation=False,
            verbose=False
        )

    @torch.no_grad()
    def extract_embeddings(self, audio):

        audio = validate_audio(audio)

        audio_list = [
            sample.numpy()
            for sample in audio
        ]

        embeddings = self.encoder.get_embeddings(
            audio_list,
            sr=16000
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float64
        )

        if embeddings.ndim != 2:

            raise ValueError(
                f"Unexpected embedding shape: "
                f"{embeddings.shape}"
            )

        if not np.isfinite(embeddings).all():

            raise ValueError(
                "Non-finite audio embeddings"
            )

        return embeddings

    def score(
        self,
        reference_audio,
        generated_audio
    ):

        reference_embeddings = (
            self.extract_embeddings(
                reference_audio
            )
        )

        generated_embeddings = (
            self.extract_embeddings(
                generated_audio
            )
        )

        return frechet_distance(
            reference_embeddings,
            generated_embeddings
        )


def compute_dnsmos(
    audio,
    sample_rate=16000,
    batch_size=8
):

    from torchmetrics.functional.audio.dnsmos import (
        deep_noise_suppression_mean_opinion_score
    )

    audio = validate_audio(audio)

    if batch_size <= 0:

        raise ValueError(
            "batch_size must be positive"
        )

    all_scores = []

    for start in range(
        0,
        len(audio),
        batch_size
    ):

        batch = audio[
            start:start + batch_size
        ]

        scores = (
            deep_noise_suppression_mean_opinion_score(
                preds=batch,
                fs=sample_rate,
                personalized=False,
                device="cpu",
                num_threads=1
            )
        )

        all_scores.append(
            scores.detach().cpu()
        )

    scores = torch.cat(
        all_scores,
        dim=0
    )

    if scores.shape != (len(audio), 4):

        raise ValueError(
            f"Unexpected DNSMOS shape: "
            f"{scores.shape}"
        )

    if not torch.isfinite(scores).all():

        raise ValueError(
            "Non-finite DNSMOS scores"
        )

    return {
        "p808": scores[:, 0],
        "sig": scores[:, 1],
        "bak": scores[:, 2],
        "ovrl": scores[:, 3]
    }


def summarize_dnsmos(scores):

    summary = {}

    for metric, values in scores.items():

        values = values.double()

        summary[metric] = {

            "mean": values.mean().item(),

            "std": (
                values.std(unbiased=True).item()
                if len(values) > 1
                else 0.0
            )
        }

    return summary
