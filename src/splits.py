"""Validation helpers for persisted clean-signal block assignments."""


def validate_splits(
    splits: dict,
    *,
    seed: int,
    fs_hz: int,
    block_samples: int,
    gap_samples: int,
    total_samples: int,
) -> None:
    n_blocks = total_samples // block_samples
    expected = {
        "seed": seed,
        "fs_hz": fs_hz,
        "block_samples": block_samples,
        "gap_samples": gap_samples,
        "n_blocks": n_blocks,
        "total_samples": total_samples,
    }
    for key, value in expected.items():
        if splits.get(key) != value:
            raise ValueError(f"splits.json has {key}={splits.get(key)!r}, expected {value!r}")

    assigned = []
    for name in ("train", "val", "test"):
        blocks = splits.get(name)
        if not isinstance(blocks, list) or any(type(block) is not int for block in blocks):
            raise ValueError(f"splits.json {name} assignment must be a list of integer block indices")
        if len(blocks) != len(set(blocks)):
            raise ValueError(f"splits.json contains duplicate {name} block indices")
        assigned.extend(blocks)
    if sorted(assigned) != list(range(n_blocks)):
        raise ValueError("splits.json train/val/test must partition every block exactly once")
