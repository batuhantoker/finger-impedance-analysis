"""Atomic output publication preserves old files and concurrent writers."""

import pytest

from finger_impedance._io import atomic_output_path


@pytest.mark.parametrize("overwrite", [False, True])
def test_atomic_output_hides_partial_writes(tmp_path, overwrite):
    destination = tmp_path / "result.npz"
    if overwrite:
        destination.write_bytes(b"old")
    with atomic_output_path(destination, overwrite=overwrite) as temporary:
        assert temporary.suffix == ".npz"
        temporary.write_bytes(b"new")
        assert destination.read_bytes() == b"old" if overwrite else not destination.exists()
    assert destination.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("overwrite", [False, True])
def test_failed_atomic_output_preserves_destination(tmp_path, overwrite):
    destination = tmp_path / "result.npz"
    if overwrite:
        destination.write_bytes(b"old")
    with pytest.raises(OSError, match="disk full"):
        with atomic_output_path(destination, overwrite=overwrite) as temporary:
            temporary.write_bytes(b"partial")
            raise OSError("disk full")
    assert destination.read_bytes() == b"old" if overwrite else not destination.exists()
    assert list(tmp_path.iterdir()) == ([destination] if overwrite else [])


def test_atomic_output_does_not_replace_concurrent_writer(tmp_path):
    destination = tmp_path / "result.npz"
    with pytest.raises(FileExistsError):
        with atomic_output_path(destination) as temporary:
            temporary.write_bytes(b"ours")
            destination.write_bytes(b"theirs")
    assert destination.read_bytes() == b"theirs"
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_output_does_not_follow_destination_symlink(tmp_path):
    target = tmp_path / "unrelated.npz"
    target.write_bytes(b"keep")
    destination = tmp_path / "result.npz"
    destination.symlink_to(target)
    with pytest.raises(FileExistsError):
        with atomic_output_path(destination):
            pytest.fail("existing output must be rejected")
    with atomic_output_path(destination, overwrite=True) as temporary:
        temporary.write_bytes(b"new")
    assert target.read_bytes() == b"keep"
    assert destination.read_bytes() == b"new"
    assert not destination.is_symlink()
