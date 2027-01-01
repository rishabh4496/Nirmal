"""Standalone LTX worker regression and opt-in CUDA restoration checks."""

import builtins
import os
import symtable
from itertools import islice
from pathlib import Path

import pytest


def test_worker_functions_have_no_undefined_globals() -> None:
    path = Path(__file__).parents[1] / "nirmal" / "engines" / "ltx_subprocess_entry.py"
    module = symtable.symtable(path.read_text(encoding="utf-8"), str(path), "exec")
    defined = set(vars(builtins)) | {"__file__", "__package__", "__spec__"}
    defined.update(
        symbol.get_name()
        for symbol in module.get_symbols()
        if symbol.is_imported() or symbol.is_assigned()
    )

    missing = []
    scopes = module.get_children()
    while scopes:
        scope = scopes.pop()
        scopes.extend(scope.get_children())
        for symbol in scope.get_symbols():
            if symbol.is_global() and symbol.is_referenced() and symbol.get_name() not in defined:
                missing.append(f"{scope.get_name()} (line {scope.get_lineno()}): {symbol.get_name()}")

    assert not missing, missing


@pytest.mark.skipif(not os.getenv("NIRMAL_LTX_TEST_VIDEO"), reason="requires a local CUDA test clip")
def test_standalone_ltx_restores_two_windows(tmp_path: Path) -> None:
    """Use a well-lit, textured clip with at least 18 frames and a real v1.2 installation."""
    import av
    import numpy as np

    from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig

    worker = Path(os.environ["NIRMAL_LTX_TEST_PYTHON"])
    config = LtxWorkerConfig(
        enabled=True,
        python_executable=worker,
        weights_root=Path(os.environ["NIRMAL_LTX_TEST_WEIGHTS"]),
        weights_version="ltx-v1.2",
        cache_root=tmp_path / "cache",
        temp_root=tmp_path / "requests",
    )
    client = LtxWorkerClient(config)
    with av.open(os.environ["NIRMAL_LTX_TEST_VIDEO"]) as video:
        frames = [
            frame.reformat(width=320, height=192, format="rgb24").to_ndarray()
            for frame in islice(video.decode(video=0), 18)
        ]
    crops = np.stack(frames)
    assert crops.shape == (18, 192, 320, 3)
    # Degrade a central square into 12x12 pixel blocks, retaining scene context.
    patch = crops[:, 48:144, 112:208]
    blocks = patch.reshape(18, 8, 12, 8, 12, 3).mean(axis=(2, 4))
    patch[:] = blocks.repeat(12, axis=1).repeat(12, axis=2)

    lead = None
    with client.persistent_session() as daemon:
        for index, window in enumerate(np.split(crops, 2)):
            result = daemon.restore(window, lead=lead)
            print(result.runtime)
            assert result.runtime["runtime_backend"] == "standalone-ltx-core"
            assert Path(result.runtime["executable"]).samefile(worker)
            assert result.runtime["daemon_reused"] is (index > 0)
            assert result.shape == window.shape
            assert result.color_order == "RGB" and result.dtype == "uint8"
            restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
            for source, output in zip(window, restored):
                assert not np.array_equal(source[48:144, 112:208], output[48:144, 112:208])
                assert output.std() > 10
                assert np.corrcoef(source.ravel(), output.ravel())[0, 1] > 0.75
            lead = restored[-1:]
    assert not daemon.running
    assert not any((tmp_path / "requests").iterdir())
