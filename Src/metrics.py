import torch

from scipy.signal import welch


def magnitude_spectrogram(
    audio,
    n_fft=1024,
    hop_length=256,
    win_length=1024
):
    """
    Convert batched waveforms into
    magnitude spectrograms.

    Input:
        audio: (B, T)

    Output:
        magnitude: (B, F, Frames)
    """

    if audio.ndim != 2:
        raise ValueError(
            "Expected audio shape (B, T)"
        )

    audio = audio.float()

    window = torch.hann_window(
        win_length,
        device=audio.device,
        dtype=audio.dtype
    )

    spectrum = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True
    )

    return spectrum.abs()

def log_spectral_distance(
    prediction,
    target,
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    eps=1e-7
):

    if prediction.shape != target.shape:
        raise ValueError("Audio shape mismatch")

    pred_mag = magnitude_spectrogram(
        prediction,
        n_fft,
        hop_length,
        win_length
    )

    target_mag = magnitude_spectrogram(
        target,
        n_fft,
        hop_length,
        win_length
    )

    pred_db = 20 * torch.log10(
        pred_mag.clamp_min(eps)
    )

    target_db = 20 * torch.log10(
        target_mag.clamp_min(eps)
    )

    squared_error = (
        pred_db - target_db
    ).square()

    frame_lsd = squared_error.mean(
        dim=1
    ).sqrt()

    sample_lsd = frame_lsd.mean(
        dim=1
    )

    return sample_lsd

def spectral_convergence(
    prediction,
    target,
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    eps=1e-7
):

    if prediction.shape != target.shape:
        raise ValueError("Audio shape mismatch")

    pred_mag = magnitude_spectrogram(
        prediction,
        n_fft,
        hop_length,
        win_length
    )

    target_mag = magnitude_spectrogram(
        target,
        n_fft,
        hop_length,
        win_length
    )

    numerator = torch.linalg.vector_norm(
        pred_mag - target_mag,
        dim=(1, 2)
    )

    denominator = torch.linalg.vector_norm(
        target_mag,
        dim=(1, 2)
    )

    return numerator / denominator.clamp_min(eps)

def matrix_sqrt_psd(matrix):

    matrix = (
        matrix + matrix.T
    ) / 2

    eigenvalues, eigenvectors = (
        torch.linalg.eigh(matrix)
    )

    eigenvalues = eigenvalues.clamp_min(0)

    return (
        eigenvectors
        * eigenvalues.sqrt().unsqueeze(0)
    ) @ eigenvectors.T


def frechet_distance(
    reference_embeddings,
    generated_embeddings
):

    reference = torch.as_tensor(
        reference_embeddings,
        dtype=torch.float64
    ).cpu()

    generated = torch.as_tensor(
        generated_embeddings,
        dtype=torch.float64
    ).cpu()

    if reference.ndim != 2 or generated.ndim != 2:
        raise ValueError(
            "Expected embeddings of shape (N, D)"
        )

    if reference.shape[1] != generated.shape[1]:
        raise ValueError(
            "Embedding dimension mismatch"
        )

    if len(reference) < 2 or len(generated) < 2:
        raise ValueError(
            "At least two embeddings are required"
        )

    if not (
        torch.isfinite(reference).all()
        and torch.isfinite(generated).all()
    ):
        raise ValueError("Non-finite embeddings")

    mu_r = reference.mean(dim=0)
    mu_g = generated.mean(dim=0)

    cov_r = torch.cov(reference.T).reshape(
        reference.shape[1],
        reference.shape[1]
    )

    cov_g = torch.cov(generated.T).reshape(
        generated.shape[1],
        generated.shape[1]
    )

    mean_difference = (
        mu_r - mu_g
    ).square().sum()

    sqrt_cov_r = matrix_sqrt_psd(cov_r)

    middle = (
        sqrt_cov_r
        @ cov_g
        @ sqrt_cov_r
    )

    covariance_difference = torch.trace(
        cov_r
        + cov_g
        - 2 * matrix_sqrt_psd(middle)
    )

    distance = (
        mean_difference
        + covariance_difference
    )

    return distance.clamp_min(0).item()

def power_spectral_density(
    audio,
    sample_rate=16000,
    nperseg=1024
):

    if audio.ndim != 2:
        raise ValueError(
            "Expected audio shape (B, T)"
        )

    audio = (
        audio.detach()
        .float()
        .cpu()
        .numpy()
    )

    frequencies, psd = welch(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        axis=-1,
        scaling="density"
    )

    return frequencies, psd