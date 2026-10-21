# Copyright (c) 2018-2025, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Audio preprocessing transforms for audio model pipelines.

Pitfall notes (validated in WI-006 / agent_ws/tests/validate_audio_preprocessing.py):
  1. PITFALL #1 — Mel scale: librosa defaults to Slaney; torchaudio defaults to HTK.
     Always pass htk=True in librosa.feature.melspectrogram() calls.
  2. PITFALL #2 — center=True edge frames: PyTorch and librosa compute the first/last
     frames differently when center=True. Non-edge frames agree at ~130 dB SNR.
     Production uses center=True for VGGish11/YAMNet (matches training); center=False
     for GTCRN (matches postprocess ISTFT in SpeechEnhancementPostProcess).
  3. PITFALL #3 — sqrt-Hann periodicity: torch.hann_window(N) is periodic (sym=False).
     Must use scipy.signal.windows.hann(N, sym=False) ** 0.5 for GTCRN.
  4. PITFALL #4 — YAMNet power path: torchaudio VGGishLogMelSpectrogram does
     power_spec -> sqrt -> mel_scale, which equals mel @ |STFT|. Use power=1.0 in
     librosa (NOT power=2.0) to match.
  5. PITFALL #5 — YAMNet log offset is 0.001, NOT 0.01 or 1e-9.
"""

import numpy as np
import scipy.signal


def _resample_to_target(waveform, info_dict, target_sr):
    """Resample waveform to target_sr if info_dict['sample_rate'] differs.

    Dataloaders return audio at the file's native rate and record it in
    info_dict['sample_rate']; transforms must bring it to the model rate.
    """
    source_sr = info_dict.get('sample_rate', target_sr) if info_dict else target_sr
    if source_sr != target_sr:
        import librosa
        waveform = librosa.resample(waveform, orig_sr=source_sr, target_sr=target_sr)
        info_dict['sample_rate'] = target_sr
    return waveform


class AudioLoadAndResample:
    """Load audio from a file path and resample to target sample rate.

    Only active when `data` is a string (file path). Passes through numpy arrays
    unchanged. Used for --input_files CLI paths; dataloaders return waveforms directly.

    Returns a float32 1-D mono numpy waveform at target_sample_rate Hz.
    """

    def __init__(self, target_sample_rate=16000):
        self.target_sample_rate = target_sample_rate

    def __call__(self, data, info_dict):
        if not isinstance(data, str):
            return data, info_dict

        import soundfile as sf
        import librosa

        waveform, sr = sf.read(data, always_2d=False)
        waveform = waveform.astype(np.float32)

        # Stereo → mono
        if waveform.ndim == 2:
            waveform = np.mean(waveform, axis=1)

        # Resample if needed
        if sr != self.target_sample_rate:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=self.target_sample_rate)

        info_dict['sample_rate'] = self.target_sample_rate
        return waveform, info_dict


class VGGishMelSpectrogram:
    """Log-mel spectrogram for VGGish11.

    Produces shape (1, 1, 64, 126) float32 for 4 s / 16 kHz audio.

    PITFALL #1: htk=True — librosa defaults to Slaney; torchaudio uses HTK.
    PITFALL #2: center=True — matches training setup; edge-frame differences are
                acceptable and do not affect classification accuracy in practice.
    """

    def __init__(
        self,
        sample_rate=16000,
        n_fft=1024,
        hop_length=512,
        n_mels=64,
        fmin=0.0,
        fmax=8000.0,
        center=True,
        log_offset=1e-9,
        audio_duration=4.0,
        target_frames=126,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.center = center
        self.log_offset = log_offset
        self.audio_duration = audio_duration
        self.target_frames = target_frames

    def __call__(self, data, info_dict):
        import librosa

        waveform = np.asarray(data, dtype=np.float32)
        if waveform.ndim != 1:
            waveform = waveform.ravel()

        # Resample if source sample rate differs from target (e.g. UrbanSound8K files at 22050 Hz)
        source_sr = info_dict.get('sample_rate', self.sample_rate) if info_dict else self.sample_rate
        if source_sr != self.sample_rate:
            waveform = librosa.resample(waveform, orig_sr=source_sr, target_sr=self.sample_rate)

        # Pad or crop waveform to fixed duration
        target_samples = int(self.sample_rate * self.audio_duration)
        if len(waveform) < target_samples:
            waveform = np.pad(waveform, (0, target_samples - len(waveform)))
        else:
            waveform = waveform[:target_samples]

        # Log-mel spectrogram — htk=True matches torchaudio's mel_scale="htk" default
        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            center=self.center,
            htk=True,
            power=2.0,
            norm=None,
        )
        log_mel = np.log(mel + self.log_offset)  # (n_mels, T)

        # Pad or crop to target_frames
        if log_mel.shape[1] < self.target_frames:
            pad_width = self.target_frames - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)))
        else:
            log_mel = log_mel[:, :self.target_frames]

        # (n_mels, target_frames) → (1, 1, n_mels, target_frames)
        output = log_mel[np.newaxis, np.newaxis].astype(np.float32)
        return output, info_dict


class YAMNetMelSpectrogram:
    """Log-mel spectrogram for YAMNet.

    Produces shape (1, 1, 96, 64) float32 (time-first, mel-second) from the
    first 96-frame patch of the audio.

    PITFALL #1: htk=True — match torchaudio HTK scale.
    PITFALL #4: power=1.0 — YAMNet's VGGishLogMelSpectrogram does
                power_spec -> sqrt -> mel_scale; librosa power=1.0 is equivalent.
    PITFALL #5: log_offset=0.001 — NOT 0.01 or 1e-9.
    PITFALL #2: center=True — matches training setup.
    """

    def __init__(
        self,
        sample_rate=16000,
        n_fft=512,
        win_length=400,
        hop_length=160,
        n_mels=64,
        fmin=125.0,
        fmax=7500.0,
        center=True,
        log_offset=0.001,
        num_frames=96,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.center = center
        self.log_offset = log_offset
        self.num_frames = num_frames

    def __call__(self, data, info_dict):
        import librosa

        waveform = np.asarray(data, dtype=np.float32)
        if waveform.ndim != 1:
            waveform = waveform.ravel()

        # Resample if source sample rate differs from target (e.g. UrbanSound8K files at 22050 Hz)
        source_sr = info_dict.get('sample_rate', self.sample_rate) if info_dict else self.sample_rate
        if source_sr != self.sample_rate:
            waveform = librosa.resample(waveform, orig_sr=source_sr, target_sr=self.sample_rate)

        # Mel spectrogram — power=1.0 matches torchaudio's power_spec -> sqrt path
        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            center=self.center,
            htk=True,
            power=1.0,
            norm=None,
        )
        log_mel = np.log(mel + self.log_offset)  # (n_mels, T)

        # Extract first num_frames patch; zero-pad if shorter
        if log_mel.shape[1] < self.num_frames:
            pad_width = self.num_frames - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)))
        else:
            log_mel = log_mel[:, :self.num_frames]

        # Transpose to (num_frames, n_mels) — YAMNet expects time-first
        log_mel = log_mel.T  # (96, 64)

        # (num_frames, n_mels) → (1, 1, num_frames, n_mels)
        output = log_mel[np.newaxis, np.newaxis].astype(np.float32)
        return output, info_dict


class STFTTransform:
    """Complex STFT for GTCRN speech enhancement.

    Produces shape (1, 257, T, 2) float32 — (batch, freq, time, real/imag).

    PITFALL #3: sqrt-Hann window must use sym=False (periodic) to match
                torch.hann_window(N) used in GTCRN training.
    PITFALL #2: center=False — matches SpeechEnhancementPostProcess ISTFT
                (center=False avoids edge-frame discrepancies with PyTorch).
    """

    def __init__(self, n_fft=512, hop_length=256, win_length=512, center=False):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.center = center

    def __call__(self, data, info_dict):
        import librosa
        import scipy.signal

        waveform = np.asarray(data, dtype=np.float32)
        if waveform.ndim != 1:
            waveform = waveform.ravel()

        # sqrt-Hann window — periodic (sym=False) matches torch.hann_window default
        window = scipy.signal.windows.hann(self.win_length, sym=False) ** 0.5

        stft = librosa.stft(
            y=waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=self.center,
        )
        # stft: (257, T) complex64

        # Stack real/imag along last axis → (257, T, 2); add batch → (1, 257, T, 2)
        stft_ri = np.stack([stft.real, stft.imag], axis=-1)  # (257, T, 2)
        output = stft_ri[np.newaxis].astype(np.float32)       # (1, 257, T, 2)
        return output, info_dict


class GCRNSTFTTransform:
    """Complex STFT for GCRN speech enhancement.

    Produces shape (1, 2, 401, 161) float32 — (batch, real/imag, time=401, freq=161)
    for 4s / 16kHz audio (64000 samples).

    Uses Hamming window (sym=True) matching GCRN training code
    (repos/GCRN-complex-qat/src/stft.py: hamming(320) with default sym=True).
    center=True reproduces the zero-padding of F.conv1d(..., padding=160) in the
    reference (win_size - hop_size = 320 - 160 = 160).

    Unlike GTCRN (variable-length), GCRN expects a fixed 4-second input —
    the waveform is padded/truncated to audio_duration * sample_rate samples.

    Frame count: center=True pads by n_fft//2=160 on each side →
    effective_length = 64000 + 320 = 64320; T = 1 + floor((64320-320)/160) = 401.

    Note: tensor layout (B, RI, T, F) differs from GTCRN's (B, F, T, RI).
    """

    def __init__(
        self,
        sample_rate=16000,
        audio_duration=4.0,
        n_fft=320,
        hop_length=160,
        win_length=320,
        center=True,
    ):
        self.sample_rate = sample_rate
        self.audio_duration = audio_duration
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.center = center

    def __call__(self, data, info_dict):
        import librosa
        import scipy.signal

        waveform = np.asarray(data, dtype=np.float32)
        if waveform.ndim != 1:
            waveform = waveform.ravel()

        # Pad or truncate to fixed duration (GCRN requires fixed-length input)
        target_samples = int(self.sample_rate * self.audio_duration)
        if len(waveform) < target_samples:
            waveform = np.pad(waveform, (0, target_samples - len(waveform)))
        else:
            waveform = waveform[:target_samples]

        # Hamming window — sym=True (default) matches repos/GCRN-complex-qat/src/stft.py
        window = scipy.signal.windows.hamming(self.win_length, sym=True)

        stft = librosa.stft(
            y=waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=self.center,
        )
        # stft: (161, T) complex64

        # Stack real/imag as channel axis → (2, 161, T); transpose to (2, T, 161)
        stft_ri = np.stack([stft.real, stft.imag], axis=0)  # (2, 161, T)
        stft_ri = stft_ri.transpose(0, 2, 1)                # (2, T, 161)

        # Add batch dimension → (1, 2, T, 161)
        output = stft_ri[np.newaxis].astype(np.float32)      # (1, 2, T, 161)
        return output, info_dict


class GenericSTFTTransform:
    """Config-driven complex STFT for speech enhancement preprocessing.

    Supports all window types (hann, hamming, sqrt_hann), center modes, and
    output tensor layouts. Window `sym` is inferred from window type:
      - sqrt_hann -> sym=False (periodic, matches torch.hann_window)
      - hamming   -> sym=True  (matches GCRN training code)
      - else      -> sym=False (default periodic)

    Output formats (three-part naming: ch/freq/time, consistent with STFT):
      - freq_time_ri       : (B, F, T, 2)  -- GTCRN default
      - ri_time_freq       : (B, 2, T, F)  -- GCRN default
      - ri_freq_time : (B, 2, F, T)  -- alternative

    Optional fixed-length padding/crop via `audio_duration` (for GCRN-style models).
    """

    WINDOW_FUNCS = {
        "hann": lambda n, sym: scipy.signal.windows.hann(n, sym=sym),
        "hamming": lambda n, sym: scipy.signal.windows.hamming(n, sym=sym),
        "sqrt_hann": lambda n, sym: scipy.signal.windows.hann(n, sym=sym) ** 0.5,
        "none": lambda n, sym: None,
    }

    VALID_OUTPUT_FORMATS = (
        "freq_time_ri",       # (B, F, T, 2)
        "ri_time_freq",       # (B, 2, T, F)
        "ri_freq_time", # (B, 2, F, T)
    )

    def __init__(
        self,
        sample_rate: int,
        stft_config,
        output_config,
        audio_duration: float = None,
    ):
        # Support both dict and SimpleNamespace/AttrDict
        def _get(cfg, key, default=None):
            if hasattr(cfg, 'get'):
                return cfg.get(key, default)
            return getattr(cfg, key, default)
        
        self.sample_rate = sample_rate
        self.n_fft = _get(stft_config, "n_fft")
        self.hop_length = _get(stft_config, "hop_length")
        self.win_length = _get(stft_config, "win_length", self.n_fft)
        self.window_type = _get(stft_config, "window")
        self.center = _get(stft_config, "center")
        self.onesided = _get(stft_config, "onesided", True)
        self.audio_duration = audio_duration
        self.output_format = _get(output_config, "format")

        if self.output_format not in self.VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"Invalid output format '{self.output_format}'. "
                f"Valid: {self.VALID_OUTPUT_FORMATS}"
            )

        # Infer window symmetry from window type (PITFALL #3)
        if self.window_type == "sqrt_hann":
            self.sym = False  # periodic, matches torch.hann_window
        elif self.window_type == "hamming":
            self.sym = True   # matches GCRN training code
        else:
            self.sym = False  # default periodic

    def __call__(self, waveform, info_dict):
        import librosa
        import scipy.signal

        waveform = np.asarray(waveform, dtype=np.float32).ravel()
        waveform = _resample_to_target(waveform, info_dict, self.sample_rate)

        # Pad/crop if audio_duration specified (for fixed-length models like GCRN)
        if self.audio_duration is not None:
            target_samples = int(self.sample_rate * self.audio_duration)
            if len(waveform) < target_samples:
                waveform = np.pad(waveform, (0, target_samples - len(waveform)))
            else:
                waveform = waveform[:target_samples]

        # Get window
        window = self.WINDOW_FUNCS[self.window_type](self.win_length, sym=self.sym)

        # Compute STFT
        stft = librosa.stft(
            y=waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=self.center,
        )  # (F, T) complex

        # Format output based on config
        return self._format_output(stft), info_dict

    def _format_output(self, stft):
        """Convert (F, T) complex to configured output format."""
        F, T = stft.shape
        ri = np.stack([stft.real, stft.imag], axis=-1)  # (F, T, 2)

        if self.output_format == "freq_time_ri":         # GTCRN: (1, F, T, 2)
            return ri[np.newaxis].astype(np.float32)
        elif self.output_format == "ri_time_freq":       # GCRN: (1, 2, T, F)
            ri_tf = ri.transpose(2, 1, 0)                # (2, T, F)
            return ri_tf[np.newaxis].astype(np.float32)
        elif self.output_format == "ri_freq_time":  # (1, 2, F, T)
            ri_ft = ri.transpose(2, 0, 1)                # (2, F, T)
            return ri_ft[np.newaxis].astype(np.float32)
        else:
            raise ValueError(f"Unknown output format: {self.output_format}")


class GenericMelSpectrogramTransform:
    """Config-driven log-mel spectrogram for audio classification preprocessing.

    Computes STFT internally, applies mel filterbank, log scaling, and frame
    selection. Supports all output tensor layouts used by existing models.

    Frame selection modes:
      - target_frames: pad/crop to exact frame count (VGGish11 style)
      - patch_frames:  take first N frames, pad if shorter (YAMNet style)
      - neither:       keep all frames (variable length)

    Output formats (three-part naming: ch/freq/time, consistent with STFT):
      - ch_freq_time  : (B, 1, freq, time)  
      - freq_time_ch  : (B, freq, time, 1)
      - ch_time_freq  : (B, 1, time, freq)

    """

    VALID_OUTPUT_FORMATS = (
        "ch_freq_time",   # (B, 1, freq, time)
        "freq_time_ch",   # (B, freq, time, 1)
        "ch_time_freq",   # (B, 1, time, freq)
    )

    def __init__(
        self,
        sample_rate: int,
        stft_config,
        mel_config,
        output_config,
        audio_duration: float = None,
    ):
        # Support both dict and SimpleNamespace/AttrDict
        def _get(cfg, key, default=None):
            if hasattr(cfg, 'get'):
                return cfg.get(key, default)
            return getattr(cfg, key, default)
        
        self.sample_rate = sample_rate
        
        # STFT params (for internal computation)
        self.n_fft = _get(stft_config, "n_fft")
        self.hop_length = _get(stft_config, "hop_length")
        self.win_length = _get(stft_config, "win_length", self.n_fft)
        self.window_type = _get(stft_config, "window")
        self.center = _get(stft_config, "center")
        self.onesided = _get(stft_config, "onesided", True)
        
        # Mel params
        self.n_mels = _get(mel_config, "n_mels")
        self.fmin = _get(mel_config, "fmin")
        self.fmax = _get(mel_config, "fmax")
        self.htk = _get(mel_config, "htk")
        self.power = _get(mel_config, "power")
        # log_offset may come from YAML as string (e.g. '1e-9')
        log_offset = _get(mel_config, "log_offset")
        self.log_offset = float(log_offset) if isinstance(log_offset, str) else log_offset
        self.normalize = _get(mel_config, "normalize", None)
        
        # Output config
        self.output_format = _get(output_config, "format")
        self.target_frames = _get(output_config, "target_frames", None)
        self.patch_frames = _get(output_config, "patch_frames", None)
        self.audio_duration = audio_duration

        if self.output_format not in self.VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"Invalid mel output format '{self.output_format}'. "
                f"Valid: {self.VALID_OUTPUT_FORMATS}"
            )

        # Infer window symmetry from window type (PITFALL #3)
        if self.window_type == "sqrt_hann":
            self.sym = False  # periodic, matches torch.hann_window
        elif self.window_type == "hamming":
            self.sym = True   # matches GCRN training code
        else:
            self.sym = False  # default periodic

    def __call__(self, waveform, info_dict):
        import librosa
        import scipy.signal

        waveform = np.asarray(waveform, dtype=np.float32).ravel()
        waveform = _resample_to_target(waveform, info_dict, self.sample_rate)

        # Pad/crop if audio_duration specified (for fixed-length models like VGGish11)
        if self.audio_duration is not None:
            target_samples = int(self.sample_rate * self.audio_duration)
            if len(waveform) < target_samples:
                waveform = np.pad(waveform, (0, target_samples - len(waveform)))
            else:
                waveform = waveform[:target_samples]

        # Get window
        window = self._window_func(self.window_type)(self.win_length, sym=self.sym)

        # Compute STFT
        stft = librosa.stft(
            y=waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=self.center,
        )  # (F, T) complex

        # Power or magnitude spectrogram
        if self.power == 2.0:
            spec = np.abs(stft) ** 2
        elif self.power == 1.0:
            spec = np.abs(stft)
        else:
            spec = np.abs(stft) ** self.power

        # Mel filterbank
        mel_basis = librosa.filters.mel(
            sr=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            htk=self.htk,
            norm=self.normalize,
        )  # (n_mels, F)

        mel = mel_basis @ spec  # (n_mels, T)

        # Log
        log_mel = np.log(mel + self.log_offset)  # (n_mels, T)

        # Frame selection
        if self.patch_frames is not None:
            # YAMNet: take first N frames, pad if needed
            if log_mel.shape[1] < self.patch_frames:
                log_mel = np.pad(log_mel, ((0, 0), (0, self.patch_frames - log_mel.shape[1])))
            else:
                log_mel = log_mel[:, :self.patch_frames]
        elif self.target_frames is not None:
            # VGGish: pad/crop to exact target
            if log_mel.shape[1] < self.target_frames:
                log_mel = np.pad(log_mel, ((0, 0), (0, self.target_frames - log_mel.shape[1])))
            else:
                log_mel = log_mel[:, :self.target_frames]
        # else: keep all frames (variable length)

        # Output format
        return self._format_output(log_mel), info_dict

    def _format_output(self, log_mel):
        """log_mel: (n_mels, T) -> configured format.
        
        Non-batch dimensions: (ch=1, freq=n_mels, time=T)
        Formats (three-part naming consistent with STFT):
          - ch_freq_time  : (B, 1, freq, time)
          - freq_time_ch  : (B, freq, time, 1)
          - ch_time_freq  : (B, 1, time, freq)
        """
        n_mels, T = log_mel.shape

        if self.output_format == "ch_freq_time":     # (B, 1, freq, time)
            return log_mel[np.newaxis, np.newaxis].astype(np.float32)
        elif self.output_format == "freq_time_ch":   # (B, freq, time, 1)
            return log_mel[np.newaxis, :, :, np.newaxis].astype(np.float32)
        elif self.output_format == "ch_time_freq":   # (B, 1, time, freq)
            return log_mel.T[np.newaxis, np.newaxis].astype(np.float32)
        else:
            raise ValueError(f"Unknown mel output format: {self.output_format}")

    @staticmethod
    def _window_func(window_type):
        """Return window function for given type."""
        import scipy.signal
        funcs = {
            "hann": lambda n, sym: scipy.signal.windows.hann(n, sym=sym),
            "hamming": lambda n, sym: scipy.signal.windows.hamming(n, sym=sym),
            "sqrt_hann": lambda n, sym: scipy.signal.windows.hann(n, sym=sym) ** 0.5,
            "none": lambda n, sym: None,
        }
        return funcs[window_type]
