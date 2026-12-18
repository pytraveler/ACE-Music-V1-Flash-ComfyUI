"""SheetSage2's STFT recovery, including device routing on machines without CUDA."""

from unittest.mock import Mock, patch

import pytest

torch = pytest.importorskip("torch")

from ace_music_flash.sheetsage import network  # noqa: E402

CUFFT_ERROR = "cuFFT error: CUFFT_INTERNAL_ERROR"


def test_spectrum_keeps_the_normal_path_on_the_selected_device():
    samples = Mock(is_cuda=True, device="cuda:1")
    window = Mock()
    with patch.object(torch, "stft") as stft:
        assert network._spectrum(samples, window) is stft.return_value
    stft.assert_called_once()
    samples.cpu.assert_not_called()
    window.cpu.assert_not_called()


@pytest.mark.parametrize("frames,extra", [(6, 0), (7, 0), (8, 11), (14, 0), (19, 239)])
def test_blocks_match_one_transform_across_edges_and_the_last_partial_hop(monkeypatch, frames, extra):
    monkeypatch.setattr(network, "STFT_BLOCK_FRAMES", 7)
    length = (frames - 1) * network.HOP + extra
    wave = torch.randn(2, length, generator=torch.Generator().manual_seed(23))
    window = torch.hann_window(network.N_FFT)
    reference = network._spectrum(wave, window)
    actual = network._spectrum_in_blocks(wave, window)
    assert actual.shape[-1] == frames
    torch.testing.assert_close(actual, reference, check_stride=True)


def test_cufft_failure_tries_gpu_blocks_before_copying_to_cpu(caplog):
    samples = Mock(is_cuda=True, device="cuda:1")
    window = Mock()
    with patch.object(torch, "stft", side_effect=RuntimeError(CUFFT_ERROR)) as stft, \
            patch.object(network, "_spectrum_in_blocks") as blocks:
        assert network._spectrum(samples, window) is blocks.return_value
    stft.assert_called_once()
    blocks.assert_called_once_with(samples, window)
    samples.cpu.assert_not_called()
    window.cpu.assert_not_called()
    assert "smaller GPU blocks" in caplog.text


def test_two_cufft_failures_retry_only_the_transform_on_cpu(caplog):
    samples = Mock(is_cuda=True, device="cuda:1")
    samples.cpu.return_value = torch.arange(9600, dtype=torch.float32)[None, ::2]
    window = Mock()
    window.cpu.return_value = torch.hann_window(network.N_FFT)
    spectrum = Mock()
    with patch.object(torch, "stft", side_effect=[RuntimeError(CUFFT_ERROR), spectrum]) as stft, \
            patch.object(network, "_spectrum_in_blocks", side_effect=RuntimeError(CUFFT_ERROR)) as blocks:
        result = network._spectrum(samples, window)
    blocks.assert_called_once_with(samples, window)
    first, retry = stft.call_args_list
    assert first.args[0] is samples and first.kwargs["window"] is window
    assert retry.args[0].is_contiguous() and torch.equal(retry.args[0], samples.cpu.return_value)
    assert retry.kwargs["window"] is window.cpu.return_value
    assert first.args[1:] == retry.args[1:] and retry.kwargs == dict(first.kwargs, window=window.cpu.return_value)
    spectrum.to.assert_called_once_with("cuda:1")
    assert result is spectrum.to.return_value
    assert "CUFFT_INTERNAL_ERROR" in caplog.text and "STFT on CPU" in caplog.text


def test_an_unrelated_error_in_a_block_stops_the_retry():
    samples = Mock(is_cuda=True, device="cuda:0")
    with patch.object(torch, "stft", side_effect=RuntimeError(CUFFT_ERROR)), \
            patch.object(network, "_spectrum_in_blocks", side_effect=RuntimeError("CUDA out of memory")), \
            pytest.raises(RuntimeError, match="CUDA out of memory"):
        network._spectrum(samples, Mock())
    samples.cpu.assert_not_called()


@pytest.mark.parametrize("cuda,message", [(False, CUFFT_ERROR), (True, "CUDA out of memory"),
                                          (True, "CUDA error: an illegal memory access was encountered")])
def test_unrelated_errors_propagate_without_retry(cuda, message):
    error = RuntimeError(message)
    with patch.object(torch, "stft", side_effect=error) as stft, pytest.raises(RuntimeError) as caught:
        network._spectrum(Mock(is_cuda=cuda), Mock())
    assert caught.value is error
    stft.assert_called_once()
