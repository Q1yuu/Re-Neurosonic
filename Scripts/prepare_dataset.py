
import argparse
import json
import shutil

from pathlib import Path

from huggingface_hub import (
    HfApi,
    hf_hub_download
)

from Src.config import ExperimentConfig

from Src.dataset import CineBrainDataset

from Src.data_integrity import (
    verify_file,
    load_pair_index,
    validate_pair_index,
    analyze_subject_split
)

from Src.preprocessing import (
    audit_eeg_channels,
    compute_eeg_statistics,
    save_eeg_statistics
)


METADATA_FILES = [
    "README.md",
    "package_manifest.json",
    "file_manifest.jsonl",
    "eeg_audio_paired/README.md",
    "eeg_audio_paired/pairing_config.json",
    "eeg_audio_paired/audio_index_width.txt",
    "eeg_audio_paired/all_subjects_pairs.npz"
]


def get_archive_names(subject_ids):

    files = [
        "audio/pcm16k_wav.tar"
    ]

    for subject in sorted(subject_ids):

        files.append(
            f"eeg/sub-{subject:04d}_EEG_merged.tar"
        )

    return files


def get_remote_metadata(config):

    api = HfApi()

    info = api.dataset_info(
        repo_id=config.repo_id,
        revision=config.revision,
        files_metadata=True
    )

    if info.sha != config.revision:
        raise RuntimeError(
            "Dataset revision mismatch"
        )

    return {
        f.rfilename: f
        for f in info.siblings
    }


def download_files(
    config,
    filenames,
    remote_metadata
):

    data_root = Path(config.data_root)

    data_root.mkdir(
        parents=True,
        exist_ok=True
    )

    for filename in filenames:

        if filename not in remote_metadata:

            raise FileNotFoundError(
                f"Missing remote file: {filename}"
            )

    required_bytes = sum(
        remote_metadata[name].size or 0
        for name in filenames
        if not (data_root / name).exists()
    )

    free_bytes = shutil.disk_usage(
        data_root
    ).free

    print(
        "Expected missing download size:",
        f"{required_bytes / 1e9:.2f} GB"
    )

    if free_bytes < required_bytes:

        raise RuntimeError(
            "Insufficient filesystem storage"
        )

    results = []

    for filename in filenames:

        print(
            f"Preparing: {filename}",
            flush=True
        )

        metadata = remote_metadata[filename]

        lfs = getattr(metadata, "lfs", None)

        sha256 = getattr(
            lfs,
            "sha256",
            None
        )

        path = hf_hub_download(
            repo_id=config.repo_id,
            repo_type="dataset",
            revision=config.revision,
            filename=filename,
            local_dir=data_root
        )

        verify_file(
            path,
            expected_size=metadata.size,
            expected_sha256=sha256
        )

        results.append({
            "path": filename,
            "size_verified": metadata.size is not None,
            "sha256_verified": sha256 is not None
        })

        print("Verified:", path)

    return results


def prepare_dataset(config, mode):

    config.validate()

    dataset_config = config.dataset

    data_root = Path(
        dataset_config.data_root
    )

    output_dir = config.output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "experiment": config.experiment_name,
        "dataset_revision": dataset_config.revision,
        "mode": mode,
        "normalization": dataset_config.normalization
    }

    # 1. Download metadata
    if mode in ("metadata", "full"):

        remote_metadata = get_remote_metadata(
            dataset_config
        )

        report["metadata_verification"] = download_files(
            dataset_config,
            METADATA_FILES,
            remote_metadata
        )

    # 2. Validate pair index
    pairs = load_pair_index(data_root)

    validate_pair_index(pairs)

    print("Pair index validation passed.")

    # 3. Verify cross-subject split
    report["split"] = analyze_subject_split(
        pairs,
        dataset_config.train_subjects,
        dataset_config.val_subjects,
        dataset_config.test_subjects
    )

    print(
        json.dumps(
            report["split"],
            indent=2
        )
    )

    # 4. Prepare full dataset if requested
    if mode == "full":

        all_subjects = sorted(
            set(dataset_config.train_subjects)
            | set(dataset_config.val_subjects)
            | set(dataset_config.test_subjects)
        )

        report["archive_verification"] = download_files(
            dataset_config,
            get_archive_names(all_subjects),
            remote_metadata
        )

    # 5. Audit available EEG archives
    if mode in ("local-check", "full"):

        available_subjects = [
            subject
            for subject in range(1, 7)
            if (
                data_root
                / "eeg"
                / f"sub-{subject:04d}_EEG_merged.tar"
            ).is_file()
        ]

        if not available_subjects:
            raise RuntimeError(
                "No local EEG archives found"
            )

        report["available_subjects"] = (
            available_subjects
        )

        report["channel_audit"] = {}

        for subject in available_subjects:

            print(
                f"Auditing subject {subject}"
            )

            dataset = CineBrainDataset(
                data_root=data_root,
                subject_ids=[subject]
            )

            report["channel_audit"][
                str(subject)
            ] = audit_eeg_channels(
                dataset,
                num_samples=20
            )

            del dataset

    # 6. Compute training-only normalization
    if (
        mode == "full"
        and dataset_config.normalization
        == "channelwise"
    ):

        print(
            "Computing training EEG statistics...",
            flush=True
        )

        raw_train_dataset = CineBrainDataset(
            data_root=data_root,
            subject_ids=dataset_config.train_subjects
        )

        mean, std = compute_eeg_statistics(
            raw_train_dataset
        )

        stats_path = (
            output_dir
            / "normalization.npz"
        )

        save_eeg_statistics(
            stats_path,
            mean,
            std,
            dataset_config.train_subjects,
            dataset_config.revision
        )

        report["normalization_path"] = str(
            stats_path
        )

        print("Saved:", stats_path)

    # 7. Save preparation report
    report_path = (
        output_dir
        / f"dataset_report_{mode}.json"
    )

    with report_path.open("w") as f:

        json.dump(
            report,
            f,
            indent=4
        )

    print(
        "Dataset report saved:",
        report_path
    )

    print("Dataset preparation completed.")

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument(
        "--mode",
        choices=[
            "metadata",
            "local-check",
            "full"
        ],
        default="local-check"
    )

    args = parser.parse_args()

    config = ExperimentConfig.load(
        args.config
    )

    prepare_dataset(
        config,
        args.mode
    )
