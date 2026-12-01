# SPDX-License-Identifier: Apache-2.0

"""Exercise the dmabuf copier end to end on a CPU device.

On a CPU device the copier registers ordinary host memory with io_uring and
issues the same READ_FIXED submissions it would issue against a DMA-BUF, so
the ring, the alignment plan, the request accounting and the tensor views are
all real. Only the GPU export and the kernel's DMA-BUF binding are out of
reach here; those run on the GPU host.
"""

import os
from contextlib import closing

import pytest

from fastsafetensors import SafeTensorsFileLoader, SingleGroup
from fastsafetensors.copier import dmabuf as dmabuf_mod
from fastsafetensors.copier.dmabuf import DmabufFileCopier
from fastsafetensors.copier.registry import copier_class_of
from fastsafetensors.io_uring_dmabuf import IoUring


def _ring_available() -> bool:
    try:
        with closing(IoUring(entries=4, buffer_slots=2)):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _ring_available(), reason="io_uring with sparse fixed buffers unavailable"
)


def _same(framework, fb, name, expect) -> bool:
    got = fb.get_tensor(name)
    if tuple(got.shape) != tuple(expect.shape) or got.dtype != expect.dtype:
        return False
    return framework.is_equal(fb.get_tensor_wrapped(name), expect)


def _reference(framework, path):
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", nogds=True, framework=framework.get_name()
    )
    loader.add_filenames({0: [path]})
    fb = loader.copy_files_to_device()
    ref = {k: fb.get_tensor(k).clone() for k in fb.key_to_rank_lidx}
    fb.close()
    loader.close()
    return ref


def test_dmabuf_selects_copier(framework, fstcpp_log):
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    try:
        assert copier_class_of(loader.copier_constructor) is DmabufFileCopier
    finally:
        loader.close()


@pytest.mark.parametrize("nogds", [False, True])
def test_dmabuf_selected_by_environment(framework, fstcpp_log, monkeypatch, nogds):
    monkeypatch.setenv("FASTSAFETENSORS_USE_DMABUF", "1")
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", nogds=nogds, framework=framework.get_name()
    )
    try:
        assert copier_class_of(loader.copier_constructor) is DmabufFileCopier
    finally:
        loader.close()


def test_environment_does_not_override_fgds(framework, monkeypatch):
    monkeypatch.setenv("FASTSAFETENSORS_USE_DMABUF", "1")
    seen = {}

    def capture(self, pg, device, copier_type, *args, **kwargs):
        seen["copier_type"] = copier_type

    base = SafeTensorsFileLoader.__mro__[1]
    monkeypatch.setattr(base, "__init__", capture)
    SafeTensorsFileLoader(
        SingleGroup(), "cpu", use_fgds=True, framework=framework.get_name()
    )
    assert seen["copier_type"] == "fgds"


@pytest.fixture
def adaptive_cap(monkeypatch):
    """Scale the caps down (floor 16 KiB, large 1 MiB) and model an early
    kernel that refuses any registration larger than the floor."""
    import errno

    floor, large = 16 * 1024, 1 << 20
    monkeypatch.setattr(dmabuf_mod, "DMABUF_REGISTER_MAX_BYTES", floor)
    monkeypatch.setattr(dmabuf_mod, "DMABUF_REGISTER_LARGE_BYTES", large)
    monkeypatch.setattr(dmabuf_mod, "_adaptive_register_bytes", large)
    monkeypatch.delenv("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", raising=False)
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_STRICT", "1")
    real = dmabuf_mod.register_destination
    calls = []

    def early_kernel(ring, base, length, target_fd, is_device, is_hip, max_bytes):
        calls.append(max_bytes)
        if min(length, max_bytes) > floor:
            raise OSError(errno.EINVAL, "Invalid argument")
        return real(ring, base, length, target_fd, is_device, is_hip, max_bytes)

    monkeypatch.setattr(dmabuf_mod, "register_destination", early_kernel)
    return floor, large, calls


def _load_and_compare(framework, path):
    ref = _reference(framework, path)
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [path]})
    fb = loader.copy_files_to_device()
    try:
        assert set(fb.key_to_rank_lidx) == set(ref)
        for name, expect in ref.items():
            assert _same(framework, fb, name, expect), name
    finally:
        fb.close()
        loader.close()


def test_dmabuf_default_cap_is_large(framework, fstcpp_log, monkeypatch):
    monkeypatch.delenv("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", raising=False)
    monkeypatch.setattr(
        dmabuf_mod, "_adaptive_register_bytes", dmabuf_mod.DMABUF_REGISTER_LARGE_BYTES
    )
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    try:
        copier = loader.copier_constructor(None, loader.device, loader.framework)
        assert copier.adaptive_register
        assert copier.register_bytes == (1 << 32) - (2 << 20)
    finally:
        loader.close()


def test_dmabuf_refused_large_cap_retries_at_floor(
    framework, big_file, fstcpp_log, adaptive_cap
):
    floor, large, calls = adaptive_cap
    _load_and_compare(framework, big_file)
    assert calls[0] == large and calls[-1] == floor
    assert dmabuf_mod._adaptive_register_bytes == floor
    # The lower cap holds for later loads: no further large attempt.
    calls.clear()
    _load_and_compare(framework, big_file)
    assert calls and set(calls) == {floor}


def test_dmabuf_explicit_cap_is_not_adapted(
    framework, big_file, fstcpp_log, monkeypatch, adaptive_cap
):
    floor, large, _calls = adaptive_cap
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", str(large))
    with pytest.raises(RuntimeError, match="dmabuf copier"):
        _load_and_compare(framework, big_file)
    assert dmabuf_mod._adaptive_register_bytes == large


@pytest.mark.parametrize("strict", [True, False])
def test_dmabuf_unsupported_target_keeps_large_cap(
    framework, big_file, fstcpp_log, monkeypatch, adaptive_cap, strict
):
    """EOPNOTSUPP on a large registration is not a size refusal.

    A file system without DMA-BUF support refuses every registration, so the
    copier must give up on the first one, without retrying at the floor and
    without lowering the cap for later loads.
    """
    import errno

    floor, large, calls = adaptive_cap
    if not strict:
        monkeypatch.delenv("FASTSAFETENSORS_DMABUF_STRICT", raising=False)

    def unsupported(ring, base, length, target_fd, is_device, is_hip, max_bytes):
        calls.append(max_bytes)
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(dmabuf_mod, "register_destination", unsupported)
    if strict:
        with pytest.raises(RuntimeError, match="not supported"):
            _load_and_compare(framework, big_file)
    else:
        _load_and_compare(framework, big_file)
    assert calls == [large]
    assert dmabuf_mod._adaptive_register_bytes == large


def test_dmabuf_refused_export_keeps_large_cap(
    framework, big_file, fstcpp_log, adaptive_cap, monkeypatch
):
    """A refused export (RuntimeError, e.g. CUresult 801) is not a size refusal."""
    floor, large, calls = adaptive_cap

    def refused(ring, base, length, target_fd, is_device, is_hip, max_bytes):
        calls.append(max_bytes)
        raise RuntimeError("cuMemGetHandleForAddressRange failed: CUresult 801")

    monkeypatch.setattr(dmabuf_mod, "register_destination", refused)
    with pytest.raises(RuntimeError, match="CUresult 801"):
        _load_and_compare(framework, big_file)
    assert calls == [large]
    assert dmabuf_mod._adaptive_register_bytes == large


def test_dmabuf_full_file_matches_nogds(framework, input_files, fstcpp_log):
    ref = _reference(framework, input_files[0])
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [input_files[0]]})
    fb = loader.copy_files_to_device()
    try:
        assert set(fb.key_to_rank_lidx) == set(ref)
        for name, expect in ref.items():
            assert _same(framework, fb, name, expect), name
    finally:
        fb.close()
        loader.close()


def test_dmabuf_small_io_size_splits_requests(
    framework, input_files, monkeypatch, fstcpp_log
):
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_IO_BYTES", "4096")
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_QUEUE_DEPTH", "3")
    ref = _reference(framework, input_files[0])
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [input_files[0]]})
    fb = loader.copy_files_to_device()
    try:
        for name, expect in ref.items():
            assert _same(framework, fb, name, expect), name
    finally:
        fb.close()
        loader.close()


def test_dmabuf_tensor_filter_reads_subset(framework, input_files, fstcpp_log):
    ref = _reference(framework, input_files[0])
    keep = sorted(ref)[: max(1, len(ref) // 2)]
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [input_files[0]]})
    loader.set_tensor_filter(lambda n: n in keep)
    fb = loader.copy_files_to_device()
    try:
        for name in keep:
            assert _same(framework, fb, name, ref[name]), name
    finally:
        fb.close()
        loader.close()


def test_dmabuf_strict_refuses_unopenable_file(
    framework, input_files, tmp_dir, monkeypatch, fstcpp_log
):
    """A read failure must surface, not silently hand back garbage."""
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_STRICT", "1")
    monkeypatch.setenv("FASTSAFETENSORS_ODIRECT", "0")
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [input_files[0]]})
    original = dmabuf_mod.register_destination

    def refuse(*args, **kwargs):
        raise OSError(95, "injected EOPNOTSUPP")

    monkeypatch.setattr(dmabuf_mod, "register_destination", refuse)
    try:
        with pytest.raises(RuntimeError, match="no DMA-BUF I/O support"):
            loader.copy_files_to_device()
    finally:
        monkeypatch.setattr(dmabuf_mod, "register_destination", original)
        loader.close()


def test_dmabuf_falls_back_to_nogds_when_not_strict(
    framework, input_files, monkeypatch, fstcpp_log
):
    monkeypatch.delenv("FASTSAFETENSORS_DMABUF_STRICT", raising=False)
    ref = _reference(framework, input_files[0])
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [input_files[0]]})

    def refuse(*args, **kwargs):
        raise OSError(95, "injected EOPNOTSUPP")

    monkeypatch.setattr(dmabuf_mod, "register_destination", refuse)
    fb = loader.copy_files_to_device()
    try:
        for name, expect in ref.items():
            assert _same(framework, fb, name, expect), name
    finally:
        fb.close()
        loader.close()


def test_dmabuf_config_extension_keeps_copier_type():
    out = SafeTensorsFileLoader.process_extension_config({"copier_type": "dmabuf"})
    assert out == {"copier_type": "dmabuf"}


def _load_all(framework, path):
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [path]})
    fb = loader.copy_files_to_device()
    return loader, fb


@pytest.fixture
def big_file(tmp_dir):
    """A shard whose tensors straddle a 16 KiB registration cap: two tensors
    above the cap (staged), small ones between them, and a zero-length one."""
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(7)
    tensors = {
        "a.big": torch.randn(40 * 1024 // 2, dtype=torch.bfloat16),
        "b.small": torch.randn(3 * 1024 // 2, dtype=torch.bfloat16),
        "c.small": torch.randn(2 * 1024 // 2, dtype=torch.bfloat16),
        "d.empty": torch.empty(0, dtype=torch.bfloat16),
        "e.big": torch.randn(20 * 1024 // 4, dtype=torch.float32),
        "f.tail": torch.randn(1000 // 2, dtype=torch.bfloat16),
    }
    path = os.path.join(tmp_dir, "cap-fixture.safetensors")
    save_file(tensors, path)
    return path


def test_dmabuf_small_cap_splits_into_pieces(
    framework, big_file, monkeypatch, fstcpp_log
):
    """A tiny registration cap forces several pieces and an oversize tensor
    staged through extra registered buffers, all on the CPU path."""
    import gc

    from fastsafetensors import live_allocation_count
    from fastsafetensors.common import SafeTensorsMetadata

    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", str(16 * 1024))
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_IO_BYTES", str(8 * 1024))
    meta = SafeTensorsMetadata.from_file(big_file, framework)
    sizes = [f.data_offsets[1] - f.data_offsets[0] for f in meta.tensors.values()]
    assert max(sizes) > 12 * 1024, "fixture must hold a tensor above the cap"
    ref = _reference(framework, big_file)
    # Collect garbage left by earlier tests so their late frees cannot
    # move the global allocation count while this test reads it.
    gc.collect()
    before = live_allocation_count()
    submitted = []
    original = DmabufFileCopier._submit_piece

    def spy(self, piece):
        submitted.append((piece.oversize, len(piece.names)))
        return original(self, piece)

    monkeypatch.setattr(DmabufFileCopier, "_submit_piece", spy)
    loader, fb = _load_all(framework, big_file)
    try:
        assert len(submitted) >= 3
        assert any(oversize for oversize, _ in submitted), "no staged piece"
        assert any(not oversize for oversize, _ in submitted), "no direct piece"
        assert set(fb.key_to_rank_lidx) == set(ref)
        for name, expect in ref.items():
            assert _same(framework, fb, name, expect), name
        # every piece beyond the first is a live allocation of its own
        assert live_allocation_count() > before + 1
        keep = fb.get_tensor(sorted(ref)[0]).clone()
    finally:
        fb.close()
        loader.close()
    import gc

    gc.collect()
    assert live_allocation_count() == before
    assert keep is not None


def test_dmabuf_small_cap_with_tensor_filter(
    framework, big_file, monkeypatch, fstcpp_log
):
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", str(16 * 1024))
    ref = _reference(framework, big_file)
    keep = sorted(ref)[1::2]
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [big_file]})
    loader.set_tensor_filter(lambda n: n in keep)
    fb = loader.copy_files_to_device()
    try:
        for name in keep:
            assert _same(framework, fb, name, ref[name]), name
    finally:
        fb.close()
        loader.close()


def test_dmabuf_parallel_loader_chunked(framework, big_file, monkeypatch, fstcpp_log):
    """ParallelLoader sub-file chunking drives set_chunk on the copier."""
    from fastsafetensors import ParallelLoader
    from fastsafetensors.common import SafeTensorsMetadata

    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", str(16 * 1024))
    ref = _reference(framework, big_file)
    meta = SafeTensorsMetadata.from_file(big_file, framework)
    largest = max(f.data_offsets[1] - f.data_offsets[0] for f in meta.tensors.values())
    pl = ParallelLoader(
        pg=None,
        hf_weights_files=[big_file],
        device="cpu",
        copier_type="dmabuf",
        use_tqdm_on_load=False,
        max_batch_bytes=largest + 4096,
        framework=framework.get_name(),
    )
    seen = {}
    try:
        for name, tensor in pl.iterate_weights():
            seen[name] = tensor
    finally:
        pl.close()
    assert set(seen) == set(ref)
    import torch

    for name, expect in ref.items():
        assert torch.equal(seen[name], expect), name


def test_dmabuf_many_reads_wrap_the_ring(framework, big_file, monkeypatch, fstcpp_log):
    """More reads than the ring holds at once: the submission queue wraps and
    the fixed-buffer index array is addressed past its first entries."""
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_IO_BYTES", "4096")
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_QUEUE_DEPTH", "4")
    ref = _reference(framework, big_file)
    assert os.path.getsize(big_file) > 16 * 4096
    loader, fb = _load_all(framework, big_file)
    try:
        for name, expect in ref.items():
            assert _same(framework, fb, name, expect), name
    finally:
        fb.close()
        loader.close()


def _pad_header(path, data_mod):
    """Pad the header with spaces so tensor data starts at ``data_mod``
    modulo 4 KiB, as a file with an unpadded header would."""
    import struct

    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = f.read(n)
        body = f.read()
    pad = (data_mod - 8 - n) % 4096
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", n + pad) + header + b" " * pad + body)


@pytest.fixture
def misaligned_file(tmp_dir):
    """Tensor data at byte 280 modulo 4 KiB (8 modulo 16), with tensors at
    page, 16-byte and odd offsets inside the data section and one tensor
    above a 16 KiB registration cap."""
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(11)
    tensors = {
        "a.page": torch.randn(4096 // 2, dtype=torch.bfloat16),
        "b.big": torch.randn(40 * 1024 // 2, dtype=torch.bfloat16),
        "c.odd": torch.randint(0, 255, (9,), dtype=torch.uint8),
        "d.after_odd": torch.randn(3 * 1024 // 4, dtype=torch.float32),
        "e.empty": torch.empty(0, dtype=torch.bfloat16),
        "f.tail": torch.randn(1000 // 2, dtype=torch.bfloat16),
    }
    path = os.path.join(tmp_dir, "misaligned.safetensors")
    save_file(tensors, path)
    _pad_header(path, 280)
    return path


@pytest.mark.parametrize("cap_kib", [None, 16])
@pytest.mark.parametrize("align", [16, 4096])
def test_dmabuf_aligns_tensor_data(
    framework, misaligned_file, monkeypatch, fstcpp_log, cap_kib, align
):
    """Tensor data that starts off the alignment is moved onto it, in one
    piece or several, and every value still matches the nogds reader."""
    from fastsafetensors.common import SafeTensorsMetadata

    if cap_kib is not None:
        monkeypatch.setenv("FASTSAFETENSORS_DMABUF_REGISTER_BYTES", str(cap_kib << 10))
        monkeypatch.setenv("FASTSAFETENSORS_DMABUF_IO_BYTES", str(8 * 1024))
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_ALIGN", str(align))
    want = align
    meta = SafeTensorsMetadata.from_file(misaligned_file, framework)
    assert meta.header_length % 4096 == 280
    ref = _reference(framework, misaligned_file)
    loader, fb = _load_all(framework, misaligned_file)
    try:
        assert set(fb.key_to_rank_lidx) == set(ref)
        checked = 0
        for name, expect in ref.items():
            assert _same(framework, fb, name, expect), name
            off = meta.tensors[name].data_offsets[0]
            if expect.numel() == 0:
                continue
            ptr = fb.get_tensor(name).data_ptr()
            assert ptr % want == off % want, (name, ptr % want, off % want)
            checked += 1
        assert checked == len(ref) - 1
    finally:
        fb.close()
        loader.close()


@pytest.mark.parametrize("align", [None, "1"])
def test_dmabuf_default_keeps_file_offsets(
    framework, misaligned_file, monkeypatch, fstcpp_log, align
):
    """By default, and with an alignment of 1, nothing moves: data stays at
    the file's offsets modulo 4 KiB, as the reads placed it, and every value
    still matches the nogds reader."""
    from fastsafetensors.common import SafeTensorsMetadata

    if align is None:
        monkeypatch.delenv("FASTSAFETENSORS_DMABUF_ALIGN", raising=False)
    else:
        monkeypatch.setenv("FASTSAFETENSORS_DMABUF_ALIGN", align)
    meta = SafeTensorsMetadata.from_file(misaligned_file, framework)
    ref = _reference(framework, misaligned_file)
    loader, fb = _load_all(framework, misaligned_file)
    try:
        for name, expect in ref.items():
            assert _same(framework, fb, name, expect), name
            if expect.numel() == 0:
                continue
            ptr = fb.get_tensor(name).data_ptr()
            start = meta.header_length + meta.tensors[name].data_offsets[0]
            assert ptr % 4096 == start % 4096, name
    finally:
        fb.close()
        loader.close()


def test_dmabuf_set_align_moves_for_in_place_callers(
    framework, misaligned_file, monkeypatch, fstcpp_log
):
    """A caller that drives the copier itself asks for 4096 with set_align;
    the data section then starts on a page and values are unchanged."""
    from fastsafetensors.allocation import SharedDeviceAllocation
    from fastsafetensors.common import SafeTensorsMetadata

    monkeypatch.delenv("FASTSAFETENSORS_DMABUF_ALIGN", raising=False)
    meta = SafeTensorsMetadata.from_file(misaligned_file, framework)
    ref = _reference(framework, misaligned_file)
    loader = SafeTensorsFileLoader(
        SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
    )
    loader.add_filenames({0: [misaligned_file]})
    copier = loader.copier_constructor(meta, loader.device, loader.framework)
    assert copier.align == 1
    copier.set_align(4096)
    with pytest.raises(ValueError):
        copier.set_align(24)
    gbuf = copier.submit_io(True, 1 << 30)
    owner = SharedDeviceAllocation(gbuf, loader.framework, loader.device)
    tensors = {}
    try:
        tensors = copier.wait_io(gbuf, owner=owner)
        assert copier.align_move_bytes > 0
        for name, expect in ref.items():
            t = tensors[name].get_raw()
            assert t.dtype == expect.dtype and t.equal(expect), name
            if expect.numel() == 0:
                continue
            off = meta.tensors[name].data_offsets[0]
            assert t.data_ptr() % 4096 == off % 4096, name
    finally:
        tensors = None
        owner.release()
        loader.close()


@pytest.mark.parametrize("value", ["3", "8192", "0"])
def test_dmabuf_align_rejects_bad_values(framework, monkeypatch, value):
    monkeypatch.setenv("FASTSAFETENSORS_DMABUF_ALIGN", value)
    with pytest.raises(ValueError):
        SafeTensorsFileLoader(
            SingleGroup(), "cpu", copier_type="dmabuf", framework=framework.get_name()
        )


@pytest.mark.parametrize("strict", [True, False])
def test_dmabuf_gpu_without_export_support_falls_back_up_front(
    framework, monkeypatch, strict
):
    """A GPU whose driver reports no DMA-BUF export never reaches the export."""
    from fastsafetensors.st_types import Device, DeviceType

    if strict:
        monkeypatch.setenv("FASTSAFETENSORS_DMABUF_STRICT", "1")
    else:
        monkeypatch.delenv("FASTSAFETENSORS_DMABUF_STRICT", raising=False)
    monkeypatch.setattr(dmabuf_mod, "is_gpu_found", lambda: True)
    monkeypatch.setattr(dmabuf_mod.fstcpp, "is_hip_found", lambda: False)
    asked = []

    def unsupported(index):
        asked.append(index)
        return False

    monkeypatch.setattr(dmabuf_mod, "cuda_dmabuf_supported", unsupported)
    monkeypatch.setattr(
        dmabuf_mod, "_new_ring", lambda depth: pytest.fail("ring set up")
    )
    device = Device(type=DeviceType.CUDA, index=1)
    if strict:
        with pytest.raises(RuntimeError, match="DMA_BUF_SUPPORTED is 0"):
            dmabuf_mod.init_and_check_dmabuf(device, framework=framework)
    else:
        with pytest.warns(UserWarning, match="DMA_BUF_SUPPORTED is 0"):
            assert not dmabuf_mod.init_and_check_dmabuf(device, framework=framework)
    assert asked == [1]


def test_dmabuf_missing_cuda_driver_falls_back(framework, monkeypatch):
    from fastsafetensors.st_types import Device, DeviceType

    monkeypatch.delenv("FASTSAFETENSORS_DMABUF_STRICT", raising=False)
    monkeypatch.setattr(dmabuf_mod, "is_gpu_found", lambda: True)
    monkeypatch.setattr(dmabuf_mod.fstcpp, "is_hip_found", lambda: False)

    def no_driver(index):
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(dmabuf_mod, "cuda_dmabuf_supported", no_driver)
    with pytest.warns(UserWarning, match="CUDA driver unavailable"):
        assert not dmabuf_mod.init_and_check_dmabuf(
            Device(type=DeviceType.CUDA), framework=framework
        )


def test_dmabuf_io_uring_refusal_falls_back(framework, monkeypatch):
    from fastsafetensors.st_types import Device, DeviceType

    monkeypatch.delenv("FASTSAFETENSORS_DMABUF_STRICT", raising=False)

    def refuse(depth):
        raise OSError(1, "io_uring disabled")

    monkeypatch.setattr(dmabuf_mod, "_new_ring", refuse)
    with pytest.warns(UserWarning, match="io_uring setup failed"):
        assert not dmabuf_mod.init_and_check_dmabuf(
            Device(type=DeviceType.CPU), framework=framework
        )


def test_select_copier_replaces_unavailable_dmabuf_with_nogds(framework, monkeypatch):
    from fastsafetensors.copier import registry
    from fastsafetensors.st_types import Device, DeviceType

    monkeypatch.setitem(
        registry._copier_init_checks, "dmabuf", lambda device, **kwargs: False
    )
    device = Device(type=DeviceType.CPU)
    assert registry.select_copier("dmabuf", device, framework=framework) == "nogds"
