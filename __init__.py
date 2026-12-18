"""ComfyUI-MLX-Audio: Native Apple Silicon MLX voice cloning, music, SFX, video foley, stem separation, voice denoise, Whisper captions, and broadcast audio mixing."""

from __future__ import annotations

import gc
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import comfy.audio
import folder_paths
import numpy as np
import soundfile as sf
import torch
from comfy_api.latest import ComfyExtension, IO, Types
from typing_extensions import override

_VOICE_MODELS = {
    "Qwen3-TTS 1.7B Base (8-bit MLX)": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
    "VoxCPM 2 (8-bit MLX, 48kHz)": "mlx-community/VoxCPM2-8bit",
    "OmniVoice (Local MLX)": "local:omnivoice/k2-fsa--OmniVoice",
}

_MUSIC_MODELS = {
    "MiniMax Music 3 (8-bit MLX)": "mlx-community/MiniMax-Music3-8bit",
}

_SFX_MODELS = {
    "MOSS-SoundEffect v2.0 (BF16 MLX, 48kHz)": "mlx-community/MOSS-SoundEffect-v2.0-bf16",
    "Stable Audio 3 Medium (MLX, 44.1kHz stereo)": "mlx-community/stable-audio-3-medium",
}

_FOLEY_MODELS = {
    "HunyuanVideo-Foley XXL (8-bit MLX, 48kHz)": "mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit",
}

_SEPARATE_MODES = {
    "Stem Split: Vocals + Instrumental (Mel-Band RoFormer, 44.1kHz)": "mlx-community/mel-roformer-kim-vocal-2-mlx",
    "Voice Denoise / Isolate (DeepFilterNet v3, 48kHz)": "mlx-community/DeepFilterNet-mlx",
}

_STT_MODELS = {
    "Whisper Large v3 Turbo (MLX)": "mlx-community/whisper-large-v3-turbo-asr-8bit",
}

_LUFS_TARGETS = {
    "off": None,
    "-14 LUFS (YouTube / Social / Web)": -14.0,
    "-16 LUFS (Podcast / Mobile)": -16.0,
    "-24 LKFS (TV / Broadcast)": -24.0,
}

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _resolve_model_target(selection: str, mapping: dict[str, str], custom_model: str = "") -> str:
    custom = (custom_model or "").strip()
    if custom:
        candidate = Path(custom)
        if candidate.is_absolute() or custom.startswith((".", "~", "/")):
            models_root = Path(os.path.abspath(folder_paths.models_dir))
            abs_candidate = Path(os.path.abspath(candidate.expanduser()))
            if not abs_candidate.is_relative_to(models_root):
                raise ValueError(f"Local custom_model path must stay inside {models_root}")
            return str(abs_candidate)
        return custom

    target = mapping[selection]
    if target.startswith("local:"):
        rel = target[len("local:") :]
        models_root = Path(os.path.abspath(folder_paths.models_dir))
        local_path = Path(os.path.abspath(models_root / rel))
        if not local_path.is_relative_to(models_root):
            raise ValueError(f"Invalid model path: {rel}")
        if not local_path.exists():
            raise FileNotFoundError(f"Local MLX model directory not found: {local_path}")
        return str(local_path)
    return target


def _unload_cached_models() -> None:
    if not _MODEL_CACHE:
        return
    _MODEL_CACHE.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def _load_mlx_model(category: str, model_id: str) -> Any:
    key = (category, model_id)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    _unload_cached_models()
    if category == "tts":
        from mlx_audio.tts.utils import load_model

        model = load_model(model_id)
    elif category == "music":
        from mlx_audio.music.utils import load_model

        model = load_model(model_id)
    elif category == "v2a":
        from mlx_audio.v2a.utils import load_model

        model = load_model(model_id)
    elif category == "moss_sfx":
        try:
            from moss_sfx_mlx.pipeline_mlx import MossSoundEffectPipeline
        except ImportError as exc:
            raise ImportError(
                "MOSS-SoundEffect v2.0 MLX requires moss-sfx-mlx. Install with: "
                "pip install --no-deps https://github.com/xocialize/moss-soundeffect-mlx/archive/refs/heads/main.tar.gz"
            ) from exc

        if not os.path.isdir(model_id):
            from huggingface_hub import snapshot_download

            model_id = snapshot_download(model_id)
        model = MossSoundEffectPipeline.from_pretrained(model_id)
    elif category == "mel_roformer":
        from mlx_audio.sts.models.mel_roformer import MelRoFormer

        model = MelRoFormer.from_pretrained(model_id)
    elif category == "deepfilternet":
        from mlx_audio.sts.models.deepfilternet import DeepFilterNetModel

        model = DeepFilterNetModel.from_pretrained(model_id)
    elif category == "stt":
        from mlx_audio.stt.utils import load_model

        model = load_model(model_id)
    else:
        raise ValueError(f"Unknown MLX audio category: {category}")

    _MODEL_CACHE[key] = model
    return model


def _write_comfy_audio_to_temp_wav(audio: dict[str, Any]) -> str:
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim == 2:
        mono = waveform.mean(dim=0)
    else:
        mono = waveform
    samples = mono.detach().cpu().to(torch.float32).numpy()

    fd, path = tempfile.mkstemp(prefix="comfy_mlx_ref_", suffix=".wav")
    os.close(fd)
    sf.write(path, samples, sample_rate, subtype="FLOAT")
    return path


def _resolve_video_to_path(video: Any) -> tuple[str, bool]:
    source = video.get_stream_source() if hasattr(video, "get_stream_source") else None
    if isinstance(source, (str, Path)) and os.path.isfile(str(source)):
        return str(source), False

    fd, path = tempfile.mkstemp(prefix="comfy_mlx_foley_", suffix=".mp4")
    os.close(fd)
    video.save_to(path, format=Types.VideoContainer.MP4, codec="auto", preset="ultrafast")
    return path, True


def _numpy_audio_to_comfy(arr: np.ndarray, sample_rate: int) -> dict[str, Any]:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        tensor = torch.from_numpy(np.ascontiguousarray(arr))
    elif arr.ndim == 1:
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0)
    elif arr.ndim == 2:
        # mlx-audio stereo outputs (samples, channels)
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            arr = arr.T
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
    else:
        raise ValueError(f"Unexpected audio array shape from MLX model: {arr.shape}")
    return {"waveform": tensor, "sample_rate": int(sample_rate)}


class MLXVoiceClone(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXVoiceClone",
            display_name="MLX Voice Clone / TTS",
            category="audio/mlx",
            description="Native Apple Silicon MLX voice cloning and TTS (Qwen3-TTS 1.7B, VoxCPM 2 48kHz, OmniVoice).",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=list(_VOICE_MODELS.keys()),
                    default="Qwen3-TTS 1.7B Base (8-bit MLX)",
                ),
                IO.String.Input(
                    "text",
                    multiline=True,
                    default="Hello! This is a cloned voice running natively on Apple Silicon Metal.",
                ),
                IO.Audio.Input("ref_audio", optional=True),
                IO.String.Input(
                    "ref_text",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Transcript of ref_audio (recommended for Qwen3-TTS ICL mode, OmniVoice, and VoxCPM 2 continuation).",
                ),
                IO.String.Input(
                    "instruct",
                    multiline=False,
                    default="",
                    optional=True,
                    tooltip="Voice description or style cue (VoxCPM 2 voice design or OmniVoice instruct).",
                ),
                IO.String.Input(
                    "language",
                    default="auto",
                    optional=True,
                    tooltip="Language code (auto, english, chinese, japanese, etc.).",
                ),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Int.Input(
                    "steps",
                    default=0,
                    min=0,
                    max=64,
                    tooltip="Diffusion steps (0 = model default: 10 for VoxCPM 2, 32 for OmniVoice; ignored by Qwen3-TTS).",
                ),
                IO.Float.Input(
                    "cfg",
                    default=2.0,
                    min=1.0,
                    max=10.0,
                    step=0.1,
                    tooltip="Guidance scale for VoxCPM 2 / OmniVoice.",
                ),
                IO.Float.Input(
                    "temperature",
                    default=0.9,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Sampling temperature for Qwen3-TTS.",
                ),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after generation.",
                ),
                IO.String.Input(
                    "custom_model",
                    default="",
                    optional=True,
                    tooltip="Optional HuggingFace repo ID or local path inside models/.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        model: str,
        text: str,
        seed: int,
        steps: int,
        cfg: float,
        temperature: float,
        unload_after: bool,
        ref_audio: dict[str, Any] | None = None,
        ref_text: str = "",
        instruct: str = "",
        language: str = "auto",
        custom_model: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        if not text or not text.strip():
            raise ValueError("MLXVoiceClone requires non-empty text.")

        target = _resolve_model_target(model, _VOICE_MODELS, custom_model)
        tts_model = _load_mlx_model("tts", target)
        model_type = str(
            getattr(tts_model, "model_type", "")
            or getattr(getattr(tts_model, "config", None), "model_type", "")
        ).lower()

        mx.random.seed(int(seed))
        np.random.seed(int(seed) % (2**32))

        ref_path = _write_comfy_audio_to_temp_wav(ref_audio) if ref_audio is not None else None
        clean_ref_text = (ref_text or "").strip() or None
        clean_instruct = (instruct or "").strip() or None
        clean_lang = (language or "auto").strip() or "auto"

        try:
            if "omnivoice" in model_type:
                lang_arg = "None" if clean_lang.lower() in ("auto", "none") else clean_lang
                inst_arg = clean_instruct if clean_instruct is not None else "None"
                num_steps = steps if steps > 0 else 32
                results = tts_model.generate(
                    text=text.strip(),
                    language=lang_arg,
                    instruct=inst_arg,
                    ref_audio=ref_path,
                    ref_text=clean_ref_text,
                    num_steps=num_steps,
                    guidance_scale=cfg,
                )
            elif "voxcpm2" in model_type:
                num_steps = steps if steps > 0 else 10
                gen_kwargs: dict[str, Any] = {
                    "text": text.strip(),
                    "instruct": clean_instruct,
                    "inference_timesteps": num_steps,
                    "cfg_value": cfg,
                }
                if ref_path is not None and clean_ref_text is not None:
                    gen_kwargs["prompt_audio"] = ref_path
                    gen_kwargs["prompt_text"] = clean_ref_text
                elif ref_path is not None:
                    gen_kwargs["ref_audio"] = ref_path
                results = tts_model.generate(**gen_kwargs)
            else:
                gen_kwargs = {
                    "text": text.strip(),
                    "lang_code": clean_lang,
                    "ref_audio": ref_path,
                    "ref_text": clean_ref_text,
                    "instruct": clean_instruct,
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = temperature
                results = tts_model.generate(**gen_kwargs)

            chunks: list[np.ndarray] = []
            sample_rate = int(getattr(tts_model, "sample_rate", 24000))
            for result in results:
                chunks.append(np.asarray(result.audio, dtype=np.float32))
                sample_rate = int(result.sample_rate)

            if not chunks:
                raise RuntimeError(f"MLXVoiceClone ({target}) produced no audio.")

            audio_np = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            comfy_audio = _numpy_audio_to_comfy(audio_np, sample_rate)
        finally:
            if ref_path is not None and os.path.exists(ref_path):
                os.unlink(ref_path)
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(comfy_audio)


class MLXMusicGenerate(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXMusicGenerate",
            display_name="MLX Music Generate (MiniMax 3)",
            category="audio/mlx",
            description="Native Apple Silicon MLX full-song music generation (MiniMax Music 3).",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=list(_MUSIC_MODELS.keys()),
                    default="MiniMax Music 3 (8-bit MLX)",
                ),
                IO.String.Input(
                    "caption",
                    multiline=True,
                    default="Upbeat synthwave track with warm analog pads, punchy electronic drums, driving bassline, 118 BPM",
                ),
                IO.String.Input(
                    "lyrics",
                    multiline=True,
                    default="[instrumental]",
                    tooltip="Song lyrics with section markers like [Verse], [Chorus], or [instrumental] for instrumental tracks.",
                ),
                IO.Float.Input("duration", default=30.0, min=5.0, max=360.0, step=1.0),
                IO.Int.Input("steps", default=30, min=1, max=30),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after generation.",
                ),
                IO.String.Input(
                    "custom_model",
                    default="",
                    optional=True,
                    tooltip="Optional HuggingFace repo ID or local path inside models/.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        model: str,
        caption: str,
        lyrics: str,
        duration: float,
        steps: int,
        seed: int,
        unload_after: bool,
        custom_model: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        if not caption or not caption.strip():
            raise ValueError("MLXMusicGenerate requires a non-empty music caption.")

        target = _resolve_model_target(model, _MUSIC_MODELS, custom_model)
        music_model = _load_mlx_model("music", target)
        clean_lyrics = (lyrics or "").strip() or "[instrumental]"

        try:
            chunks: list[np.ndarray] = []
            sample_rate = int(getattr(music_model, "sample_rate", 44100))
            for result in music_model.generate(
                text=caption.strip(),
                lyrics=clean_lyrics,
                duration=float(duration),
                steps=int(steps),
                seed=int(seed),
            ):
                chunks.append(np.asarray(result.audio, dtype=np.float32))
                sample_rate = int(result.sample_rate)

            if not chunks:
                raise RuntimeError(f"MLXMusicGenerate ({target}) produced no audio.")

            audio_np = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            comfy_audio = _numpy_audio_to_comfy(audio_np, sample_rate)
        finally:
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(comfy_audio)


class MLXSoundEffects(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXSoundEffects",
            display_name="MLX Sound Effects (MOSS v2 / Stable Audio 3)",
            category="audio/mlx",
            description="Native Apple Silicon MLX text-to-SFX generation (MOSS-SoundEffect v2.0 48kHz BF16 and Stable Audio 3 Medium 44.1kHz stereo).",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=list(_SFX_MODELS.keys()),
                    default="MOSS-SoundEffect v2.0 (BF16 MLX, 48kHz)",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="Heavy wooden door creaks open slowly in a quiet stone hallway, subtle echoing footsteps",
                ),
                IO.String.Input(
                    "negative_prompt",
                    multiline=False,
                    default="",
                    optional=True,
                    tooltip="Optional negative prompt to avoid unwanted artifacts or music.",
                ),
                IO.Float.Input(
                    "duration",
                    default=5.0,
                    min=1.0,
                    max=60.0,
                    step=0.5,
                    tooltip="Duration in seconds (MOSS-SoundEffect v2.0 max 30s; Stable Audio 3 Medium supports longer).",
                ),
                IO.Int.Input(
                    "steps",
                    default=0,
                    min=0,
                    max=150,
                    tooltip="Diffusion steps (0 = model default: 60 for MOSS-SoundEffect v2.0 [50-100 recommended], 8 for Stable Audio 3 Medium).",
                ),
                IO.Float.Input(
                    "cfg_scale",
                    default=0.0,
                    min=0.0,
                    max=15.0,
                    step=0.1,
                    tooltip="Guidance scale (0 = model default: 4.0 for MOSS-SoundEffect v2.0, 1.0 for Stable Audio 3 Medium).",
                ),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after generation.",
                ),
                IO.String.Input(
                    "custom_model",
                    default="",
                    optional=True,
                    tooltip="Optional HuggingFace repo ID or local path inside models/.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        model: str,
        prompt: str,
        duration: float,
        steps: int,
        cfg_scale: float,
        seed: int,
        unload_after: bool,
        negative_prompt: str = "",
        custom_model: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        if not prompt or not prompt.strip():
            raise ValueError("MLXSoundEffects requires a non-empty prompt.")

        target = _resolve_model_target(model, _SFX_MODELS, custom_model)
        is_moss = "moss" in target.lower()
        clean_neg = (negative_prompt or "").strip()

        try:
            if is_moss:
                pipe = _load_mlx_model("moss_sfx", target)
                num_steps = steps if steps > 0 else 60
                cfg = cfg_scale if cfg_scale > 0.0 else 4.0
                max_secs = float(getattr(pipe, "max_inference_seconds", 30))
                req_secs = min(float(duration), max_secs)
                audio_mx = pipe(
                    prompt=prompt.strip(),
                    seconds=req_secs,
                    num_inference_steps=int(num_steps),
                    cfg_scale=float(cfg),
                    seed=int(seed),
                    negative_prompt=clean_neg,
                )
                audio_np = np.asarray(audio_mx, dtype=np.float32)
                sample_rate = int(getattr(pipe, "sample_rate", 48000))
                comfy_audio = _numpy_audio_to_comfy(audio_np, sample_rate)
            else:
                sa_model = _load_mlx_model("music", target)
                num_steps = steps if steps > 0 else 8
                cfg = cfg_scale if cfg_scale > 0.0 else 1.0
                chunks: list[np.ndarray] = []
                sample_rate = int(getattr(sa_model, "sample_rate", 44100))
                for result in sa_model.generate(
                    text=prompt.strip(),
                    duration=float(duration),
                    steps=int(num_steps),
                    seed=int(seed),
                    cfg_scale=float(cfg),
                    negative_prompt=clean_neg or None,
                ):
                    chunks.append(np.asarray(result.audio, dtype=np.float32))
                    sample_rate = int(result.sample_rate)

                if not chunks:
                    raise RuntimeError(f"MLXSoundEffects ({target}) produced no audio.")
                audio_np = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
                comfy_audio = _numpy_audio_to_comfy(audio_np, sample_rate)
        finally:
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(comfy_audio)


class MLXVideoFoley(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXVideoFoley",
            display_name="MLX Video Foley / SFX (HunyuanVideo-Foley XXL)",
            category="audio/mlx",
            description="Native Apple Silicon MLX video-to-audio foley generation (HunyuanVideo-Foley XXL, 48 kHz).",
            inputs=[
                IO.Video.Input(
                    "video",
                    tooltip="Input video to generate frame-synchronized 48 kHz sound effects for.",
                ),
                IO.Combo.Input(
                    "model",
                    options=list(_FOLEY_MODELS.keys()),
                    default="HunyuanVideo-Foley XXL (8-bit MLX, 48kHz)",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Optional sound guidance prompt (e.g. 'footsteps on wet gravel, distant wind'). Leave blank for automatic visual-only foley.",
                ),
                IO.String.Input(
                    "negative_prompt",
                    multiline=False,
                    default="noisy, harsh, distorted, muffled, music",
                    optional=True,
                    tooltip="Negative prompt to avoid artifacts or unwanted background music.",
                ),
                IO.Int.Input(
                    "steps",
                    default=50,
                    min=10,
                    max=100,
                    tooltip="Flow-matching steps (50 = official highest quality; 25-30 = faster draft).",
                ),
                IO.Float.Input(
                    "guidance",
                    default=4.5,
                    min=1.0,
                    max=10.0,
                    step=0.1,
                    tooltip="Classifier-free guidance scale (4.5 = official default).",
                ),
                IO.Combo.Input(
                    "solver",
                    options=["euler", "ab2"],
                    default="euler",
                    tooltip="ODE solver (euler = upstream default, ab2 = second-order Adams-Bashforth).",
                ),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after generation.",
                ),
                IO.String.Input(
                    "custom_model",
                    default="",
                    optional=True,
                    tooltip="Optional HuggingFace repo ID or local path inside models/.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        video: Any,
        model: str,
        prompt: str,
        steps: int,
        guidance: float,
        solver: str,
        seed: int,
        unload_after: bool,
        negative_prompt: str = "noisy, harsh, distorted, muffled, music",
        custom_model: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        target = _resolve_model_target(model, _FOLEY_MODELS, custom_model)
        foley_model = _load_mlx_model("v2a", target)
        video_path, is_temp = _resolve_video_to_path(video)
        clean_neg = (negative_prompt or "noisy, harsh").strip()

        try:
            chunks: list[np.ndarray] = []
            sample_rate = int(getattr(foley_model, "sample_rate", 48000))
            for result in foley_model.generate(
                video=video_path,
                text=(prompt or "").strip(),
                steps=int(steps),
                guidance=float(guidance),
                seed=int(seed),
                solver=solver,
                negative_prompt=clean_neg,
            ):
                chunks.append(np.asarray(result.audio, dtype=np.float32))
                sample_rate = int(result.sample_rate)

            if not chunks:
                raise RuntimeError(f"MLXVideoFoley ({target}) produced no audio.")

            audio_np = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            comfy_audio = _numpy_audio_to_comfy(audio_np, sample_rate)
        finally:
            if is_temp and os.path.exists(video_path):
                os.unlink(video_path)
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(comfy_audio)


def _compute_duck_envelope(
    sidechain: torch.Tensor,
    sample_rate: int,
    duck_db: float,
    threshold_db: float,
    release_ms: float,
) -> torch.Tensor:
    """Build a smooth per-sample linear gain curve in [duck_linear, 1.0] driven by sidechain speech."""
    if duck_db >= 0.0 or sidechain.shape[-1] == 0:
        return torch.ones((1, 1, sidechain.shape[-1]), dtype=torch.float32, device=sidechain.device)

    mono = sidechain.abs().mean(dim=(0, 1))
    hop = max(1, int(round(sample_rate * 0.01)))
    win = max(hop, int(round(sample_rate * 0.03)))
    pad = win // 2
    padded = torch.nn.functional.pad(mono.unsqueeze(0).unsqueeze(0), (pad, pad), mode="reflect")
    rms = torch.nn.functional.avg_pool1d(padded * padded, kernel_size=win, stride=hop).sqrt().squeeze(0).squeeze(0)

    rms_np = rms.detach().cpu().numpy()
    thresh_lin = 10.0 ** (threshold_db / 20.0)
    duck_lin = 10.0 ** (duck_db / 20.0)
    active = (rms_np > thresh_lin).astype(np.float32)

    # 30ms lookahead so music starts dipping slightly before syllables hit
    lookahead_frames = max(1, int(round(0.03 / (hop / sample_rate))))
    if lookahead_frames > 0 and active.size > lookahead_frames:
        shifted = np.zeros_like(active)
        shifted[:-lookahead_frames] = active[lookahead_frames:]
        active = np.maximum(active, shifted)

    frame_dt = hop / float(sample_rate)
    attack_coeff = math.exp(-frame_dt / 0.025)
    release_coeff = math.exp(-frame_dt / max(0.02, release_ms / 1000.0))

    env = np.ones_like(active, dtype=np.float32)
    cur = 1.0
    for i, is_active in enumerate(active):
        target = duck_lin if is_active > 0.5 else 1.0
        coeff = attack_coeff if target < cur else release_coeff
        cur = coeff * cur + (1.0 - coeff) * target
        env[i] = cur

    env_t = torch.from_numpy(env).to(device=sidechain.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return torch.nn.functional.interpolate(env_t, size=sidechain.shape[-1], mode="linear", align_corners=False)


def _apply_lufs_mastering(waveform: torch.Tensor, sample_rate: int, target_lufs: float | None, normalize: bool) -> torch.Tensor:
    """Normalize integrated loudness to target_lufs (ITU-R BS.1770-4) with true-peak ceiling protection."""
    out = waveform.to(torch.float32)
    if target_lufs is not None and out.shape[-1] > 0:
        import pyloudnorm as pyln

        meter = pyln.Meter(sample_rate)
        np_batch = out.detach().cpu().numpy()
        mastered = []
        for b in range(np_batch.shape[0]):
            arr = np_batch[b].T  # (samples, channels)
            # pyloudnorm requires >= 0.4s block; pad short clips temporarily for measurement
            min_len = int(math.ceil(sample_rate * 0.45))
            if arr.shape[0] < min_len:
                pad_arr = np.pad(arr, ((0, min_len - arr.shape[0]), (0, 0)))
                loudness = meter.integrated_loudness(pad_arr)
            else:
                loudness = meter.integrated_loudness(arr)
            if math.isfinite(loudness) and loudness > -70.0:
                gain_db = target_lufs - loudness
                arr = arr * (10.0 ** (gain_db / 20.0))
            # Soft true-peak ceiling at -1.0 dBTP (~0.891)
            ceiling = 0.89125
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            if peak > ceiling:
                arr = np.tanh(arr / ceiling) * ceiling
            mastered.append(arr.T)
        out = torch.from_numpy(np.stack(mastered, axis=0)).to(device=waveform.device, dtype=torch.float32)
    elif normalize:
        peak = float(out.abs().max().item()) if out.numel() > 0 else 0.0
        if peak > 0.95:
            out = out * (0.95 / peak)
    return out


def _format_srt_timestamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _build_srt(segments: list[dict[str, Any]], max_chars: int) -> str:
    entries: list[str] = []
    idx = 1
    for seg in segments:
        words = seg.get("words") or []
        if words and max_chars > 0:
            cur_words: list[str] = []
            cur_start: float | None = None
            cur_end = float(seg.get("end", 0.0))
            for w in words:
                token = str(w.get("word", "")).strip()
                if not token:
                    continue
                w_start = float(w.get("start", seg.get("start", 0.0)))
                w_end = float(w.get("end", w_start))
                candidate = (" ".join(cur_words + [token])).strip()
                if cur_words and len(candidate) > max_chars:
                    s_t = cur_start if cur_start is not None else w_start
                    e_t = cur_end if cur_end > s_t else max(w_start, s_t + 0.15)
                    entries.append(
                        f"{idx}\n{_format_srt_timestamp(s_t)} --> {_format_srt_timestamp(e_t)}\n{' '.join(cur_words)}"
                    )
                    idx += 1
                    cur_words = [token]
                    cur_start = max(w_start, e_t)
                    cur_end = max(w_end, cur_start + 0.15)
                else:
                    if cur_start is None:
                        cur_start = w_start
                    cur_words.append(token)
                    cur_end = max(cur_end, w_end)
            if cur_words:
                s_t = cur_start if cur_start is not None else float(seg.get("start", 0.0))
                e_t = cur_end if cur_end > s_t else s_t + 0.15
                entries.append(
                    f"{idx}\n{_format_srt_timestamp(s_t)} --> {_format_srt_timestamp(e_t)}\n{' '.join(cur_words)}"
                )
                idx += 1
        else:
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            entries.append(
                f"{idx}\n{_format_srt_timestamp(float(seg.get('start', 0.0)))} --> {_format_srt_timestamp(float(seg.get('end', 0.0)))}\n{text}"
            )
            idx += 1
    return "\n\n".join(entries) + ("\n" if entries else "")


class MLXAudioSeparate(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXAudioSeparate",
            display_name="MLX Stem Split & Voice Denoise",
            category="audio/mlx",
            description="Native Apple Silicon MLX vocal/instrumental stem separation (Mel-Band RoFormer 44.1kHz) and 48kHz speech denoising / voice isolation (DeepFilterNet v3).",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Combo.Input(
                    "mode",
                    options=list(_SEPARATE_MODES.keys()),
                    default="Stem Split: Vocals + Instrumental (Mel-Band RoFormer, 44.1kHz)",
                ),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model and clear Metal cache after processing.",
                ),
                IO.String.Input(
                    "custom_model",
                    default="",
                    optional=True,
                    tooltip="Optional HuggingFace repo ID or local path under models/.",
                ),
            ],
            outputs=[
                IO.Audio.Output(display_name="primary_vocals_or_clean"),
                IO.Audio.Output(display_name="secondary_instrumental_or_noise"),
            ],
        )

    @classmethod
    def execute(
        cls,
        audio: dict[str, Any],
        mode: str,
        unload_after: bool,
        custom_model: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        model_id = _resolve_model_target(mode, _SEPARATE_MODES, custom_model)
        wav = audio["waveform"].to(torch.float32)
        sr = int(audio["sample_rate"])
        if wav.ndim == 2:
            wav = wav.unsqueeze(0)
        wav = wav[0]  # (C, T)

        is_denoise = "DeepFilterNet" in mode or "deepfilternet" in model_id.lower()
        try:
            if is_denoise:
                model = _load_mlx_model("deepfilternet", model_id)
                target_sr = int(model.config.sample_rate)
                if sr != target_sr:
                    wav = comfy.audio.resample(wav.unsqueeze(0), sr, target_sr)[0]
                ch_clean = []
                ch_noise = []
                for c in range(wav.shape[0]):
                    orig = wav[c].detach().cpu().numpy().astype(np.float32)
                    clean = np.asarray(model.enhance_array(orig), dtype=np.float32)
                    min_len = min(orig.shape[0], clean.shape[0])
                    ch_clean.append(clean[:min_len])
                    ch_noise.append(orig[:min_len] - clean[:min_len])
                primary = torch.from_numpy(np.stack(ch_clean, axis=0)).unsqueeze(0)
                secondary = torch.from_numpy(np.stack(ch_noise, axis=0)).unsqueeze(0)
                return IO.NodeOutput(
                    {"waveform": primary, "sample_rate": target_sr},
                    {"waveform": secondary, "sample_rate": target_sr},
                )

            model = _load_mlx_model("mel_roformer", model_id)
            target_sr = int(getattr(model.config, "sample_rate", 44100))
            if sr != target_sr:
                wav = comfy.audio.resample(wav.unsqueeze(0), sr, target_sr)[0]
            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)
            elif wav.shape[0] > 2:
                wav = wav[:2]

            orig_np = wav.detach().cpu().numpy().astype(np.float32)  # (2, T)
            total_samples = orig_np.shape[1]
            chunk_samples = int(target_sr * 8)
            overlap_samples = int(target_sr * 2)
            step_samples = max(1, chunk_samples - overlap_samples)

            if total_samples <= chunk_samples:
                x = mx.array(orig_np[None, :, :])
                voc_np = np.asarray(model(x), dtype=np.float32)[0, :, :total_samples]
            else:
                out_acc = np.zeros((2, total_samples), dtype=np.float32)
                weight_acc = np.zeros((1, total_samples), dtype=np.float32)
                fade = np.ones((1, chunk_samples), dtype=np.float32)
                ramp = np.linspace(0.0, 1.0, overlap_samples, dtype=np.float32)
                fade[:, :overlap_samples] = ramp
                fade[:, -overlap_samples:] = ramp[::-1]

                pos = 0
                while pos < total_samples:
                    end = min(total_samples, pos + chunk_samples)
                    seg = orig_np[:, pos:end]
                    valid_len = seg.shape[1]
                    if valid_len < chunk_samples:
                        seg = np.pad(seg, ((0, 0), (0, chunk_samples - valid_len)))
                    pred = np.asarray(model(mx.array(seg[None, :, :])), dtype=np.float32)[0, :, :valid_len]

                    w = fade[:, :valid_len].copy()
                    if pos == 0:
                        w[:, : min(overlap_samples, valid_len)] = 1.0
                    if end >= total_samples:
                        tail = min(overlap_samples, valid_len)
                        w[:, valid_len - tail :] = 1.0

                    out_acc[:, pos:end] += pred * w
                    weight_acc[:, pos:end] += w
                    if end >= total_samples:
                        break
                    pos += step_samples

                voc_np = out_acc / np.maximum(weight_acc, 1e-6)

            inst_np = orig_np - voc_np
            primary = torch.from_numpy(voc_np).unsqueeze(0)
            secondary = torch.from_numpy(inst_np).unsqueeze(0)
            return IO.NodeOutput(
                {"waveform": primary, "sample_rate": target_sr},
                {"waveform": secondary, "sample_rate": target_sr},
            )
        finally:
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()


class MLXTranscribe(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXTranscribe",
            display_name="MLX Whisper Transcribe & Captions",
            category="audio/mlx",
            description="Native Apple Silicon MLX Whisper transcription with word/segment timestamps, commercial SRT caption output, and JSON timing.",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Combo.Input(
                    "model",
                    options=list(_STT_MODELS.keys()),
                    default="Whisper Large v3 Turbo (MLX)",
                ),
                IO.String.Input(
                    "language",
                    default="auto",
                    tooltip="Language code (e.g. en, es, fr, ja) or 'auto' to auto-detect.",
                ),
                IO.String.Input(
                    "initial_prompt",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip="Optional brand names, product spellings, or context terms to guide Whisper.",
                ),
                IO.Int.Input(
                    "max_chars_per_caption",
                    default=42,
                    min=12,
                    max=120,
                    step=2,
                    tooltip="Maximum characters per SRT subtitle block (use 20-28 for vertical 9:16 social captions, 42 for 16:9).",
                ),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model and clear Metal cache after transcription.",
                ),
                IO.String.Input(
                    "custom_model",
                    default="",
                    optional=True,
                    tooltip="Optional HuggingFace repo ID or local path under models/.",
                ),
            ],
            outputs=[
                IO.String.Output(display_name="text"),
                IO.String.Output(display_name="srt"),
                IO.String.Output(display_name="segments_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        audio: dict[str, Any],
        model: str,
        language: str,
        max_chars_per_caption: int,
        unload_after: bool,
        initial_prompt: str = "",
        custom_model: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        model_id = _resolve_model_target(model, _STT_MODELS, custom_model)
        wav_path = _write_comfy_audio_to_temp_wav(audio)
        try:
            stt_model = _load_mlx_model("stt", model_id)
            lang = (language or "").strip()
            kwargs: dict[str, Any] = {
                "return_timestamps": True,
                "word_timestamps": True,
                "verbose": False,
            }
            if lang and lang.lower() != "auto":
                kwargs["language"] = lang
            if initial_prompt and initial_prompt.strip():
                kwargs["initial_prompt"] = initial_prompt.strip()

            result = stt_model.generate(wav_path, **kwargs)
            full_text = str(getattr(result, "text", "") or "").strip()
            raw_segments = getattr(result, "segments", None) or []

            clean_segments: list[dict[str, Any]] = []
            for seg in raw_segments:
                if isinstance(seg, dict):
                    item: dict[str, Any] = {
                        "start": round(float(seg.get("start", 0.0)), 3),
                        "end": round(float(seg.get("end", 0.0)), 3),
                        "text": str(seg.get("text", "")).strip(),
                    }
                    if seg.get("words"):
                        item["words"] = [
                            {
                                "word": str(w.get("word", "")).strip(),
                                "start": round(float(w.get("start", item["start"])), 3),
                                "end": round(float(w.get("end", item["end"])), 3),
                            }
                            for w in seg["words"]
                            if isinstance(w, dict) and str(w.get("word", "")).strip()
                        ]
                    clean_segments.append(item)

            srt_text = _build_srt(clean_segments, max_chars_per_caption)
            segments_json = json.dumps(clean_segments, indent=2, ensure_ascii=False)
            return IO.NodeOutput(full_text, srt_text, segments_json)
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()


class MLXAudioMix(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXAudioMix",
            display_name="Audio Mix (Two Tracks)",
            category="audio/mlx",
            description="Mix two audio tracks with independent dB gain, track B start offset, length/loop mode, optional voiceover auto-ducking, and broadcast LUFS mastering. Gracefully passes through if one input track is silent/empty.",
            inputs=[
                IO.Audio.Input("audio_a", optional=True),
                IO.Audio.Input("audio_b", optional=True),
                IO.Float.Input("gain_a_db", default=0.0, min=-60.0, max=24.0, step=0.5),
                IO.Float.Input("gain_b_db", default=-6.0, min=-60.0, max=24.0, step=0.5),
                IO.Float.Input(
                    "offset_b_seconds",
                    default=0.0,
                    min=0.0,
                    max=600.0,
                    step=0.1,
                    tooltip="Delay track B start time in seconds.",
                ),
                IO.Combo.Input(
                    "length_mode",
                    options=["longest", "match_a", "shortest", "loop_b_to_a"],
                    default="longest",
                ),
                IO.Boolean.Input(
                    "normalize",
                    default=True,
                    tooltip="Scale down mix if peak exceeds 0.95 to prevent clipping (when master_lufs is off).",
                ),
                IO.Float.Input(
                    "auto_duck_db",
                    default=0.0,
                    min=-30.0,
                    max=0.0,
                    step=0.5,
                    optional=True,
                    tooltip="Sidechain duck track B (music) whenever track A (voiceover) speaks. 0 = off; try -8.0 to -12.0 dB for commercials.",
                ),
                IO.Float.Input(
                    "duck_threshold_db",
                    default=-32.0,
                    min=-60.0,
                    max=-6.0,
                    step=1.0,
                    optional=True,
                    tooltip="Track A RMS level (dBFS) above which track B ducks.",
                ),
                IO.Float.Input(
                    "duck_release_ms",
                    default=350.0,
                    min=50.0,
                    max=2000.0,
                    step=25.0,
                    optional=True,
                    tooltip="How smoothly track B swells back up after voiceover pauses (ms).",
                ),
                IO.Combo.Input(
                    "master_lufs",
                    options=list(_LUFS_TARGETS.keys()),
                    default="off",
                    optional=True,
                    tooltip="Integrated broadcast loudness mastering (ITU-R BS.1770-4) with -1.0 dBTP ceiling.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        gain_a_db: float,
        gain_b_db: float,
        offset_b_seconds: float,
        length_mode: str,
        normalize: bool,
        audio_a: dict[str, Any] | None = None,
        audio_b: dict[str, Any] | None = None,
        auto_duck_db: float = 0.0,
        duck_threshold_db: float = -32.0,
        duck_release_ms: float = 350.0,
        master_lufs: str = "off",
    ) -> IO.NodeOutput:
        has_a = audio_a is not None and audio_a["waveform"].shape[-1] > 0
        has_b = audio_b is not None and audio_b["waveform"].shape[-1] > 0
        if not has_a and not has_b:
            raise ValueError("MLXAudioMix requires at least one non-empty audio input.")

        target_lufs = _LUFS_TARGETS.get(master_lufs, None)

        if not has_a:
            sr = int(audio_b["sample_rate"])
            wav = audio_b["waveform"].to(torch.float32) * (10.0 ** (gain_b_db / 20.0))
            wav = _apply_lufs_mastering(wav, sr, target_lufs, normalize)
            return IO.NodeOutput({"waveform": wav, "sample_rate": sr})

        if not has_b:
            sr = int(audio_a["sample_rate"])
            wav = audio_a["waveform"].to(torch.float32) * (10.0 ** (gain_a_db / 20.0))
            wav = _apply_lufs_mastering(wav, sr, target_lufs, normalize)
            return IO.NodeOutput({"waveform": wav, "sample_rate": sr})

        wav_a = audio_a["waveform"].to(torch.float32)
        wav_b = audio_b["waveform"].to(torch.float32)
        sr_a = int(audio_a["sample_rate"])
        sr_b = int(audio_b["sample_rate"])

        target_sr = max(sr_a, sr_b)
        if sr_a != target_sr:
            wav_a = comfy.audio.resample(wav_a, sr_a, target_sr)
        if sr_b != target_sr:
            wav_b = comfy.audio.resample(wav_b, sr_b, target_sr)

        if wav_b.device != wav_a.device:
            wav_b = wav_b.to(wav_a.device)

        batch = max(wav_a.shape[0], wav_b.shape[0])
        if wav_a.shape[0] == 1 and batch > 1:
            wav_a = wav_a.expand(batch, -1, -1)
        if wav_b.shape[0] == 1 and batch > 1:
            wav_b = wav_b.expand(batch, -1, -1)

        channels = max(wav_a.shape[1], wav_b.shape[1])
        if wav_a.shape[1] == 1 and channels > 1:
            wav_a = wav_a.expand(-1, channels, -1)
        if wav_b.shape[1] == 1 and channels > 1:
            wav_b = wav_b.expand(-1, channels, -1)

        wav_a = wav_a * (10.0 ** (gain_a_db / 20.0))
        wav_b = wav_b * (10.0 ** (gain_b_db / 20.0))

        len_a = wav_a.shape[-1]
        len_b = wav_b.shape[-1]
        offset_samples = max(0, int(round(offset_b_seconds * target_sr)))

        if length_mode == "match_a":
            out_len = len_a
        elif length_mode == "loop_b_to_a":
            out_len = len_a
            if len_b > 0 and offset_samples < out_len:
                needed = out_len - offset_samples
                repeats = math.ceil(needed / len_b)
                wav_b = wav_b.repeat(1, 1, repeats)[..., :needed]
                len_b = wav_b.shape[-1]
        elif length_mode == "shortest":
            out_len = min(len_a, offset_samples + len_b)
        else:
            out_len = max(len_a, offset_samples + len_b)

        track_a_full = torch.zeros((batch, channels, out_len), dtype=torch.float32, device=wav_a.device)
        copy_a = min(len_a, out_len)
        if copy_a > 0:
            track_a_full[..., :copy_a] = wav_a[..., :copy_a]

        track_b_full = torch.zeros((batch, channels, out_len), dtype=torch.float32, device=wav_a.device)
        if offset_samples < out_len and len_b > 0:
            copy_b = min(len_b, out_len - offset_samples)
            track_b_full[..., offset_samples : offset_samples + copy_b] = wav_b[..., :copy_b]

        if auto_duck_db < 0.0:
            duck_env = _compute_duck_envelope(
                track_a_full,
                sample_rate=target_sr,
                duck_db=auto_duck_db,
                threshold_db=duck_threshold_db,
                release_ms=duck_release_ms,
            )
            track_b_full = track_b_full * duck_env

        mixed = track_a_full + track_b_full
        mixed = _apply_lufs_mastering(mixed, target_sr, target_lufs, normalize)

        return IO.NodeOutput({"waveform": mixed, "sample_rate": target_sr})


class MLXAudioFX(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXAudioFX",
            display_name="Audio Meme FX (Bass Boost / Deep-Fry / Reverb / Pitch)",
            category="audio/mlx",
            description="Comedic and creative audio effects with safe peak limiting: heavy bass boost, deep-fry clipping, slowed + reverb, chipmunk/demon pitch shift, and lo-fi radio.",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Combo.Input(
                    "preset",
                    options=[
                        "Bass Boost (Heavy)",
                        "Meme Deep-Fry (Safe Limited)",
                        "Dramatic Slowed + Reverb",
                        "Chipmunk / Helium",
                        "Demon / Deep Voice",
                        "Phone / Radio Lo-Fi",
                        "None (Passthrough)",
                    ],
                    default="Bass Boost (Heavy)",
                ),
                IO.Float.Input("intensity", default=0.75, min=0.0, max=1.0, step=0.05),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(cls, audio: dict[str, Any], preset: str, intensity: float) -> IO.NodeOutput:
        from scipy import signal

        wav = audio["waveform"].to(torch.float32)
        sr = int(audio["sample_rate"])
        if preset == "None (Passthrough)" or intensity <= 0.0 or wav.shape[-1] == 0:
            return IO.NodeOutput({"waveform": wav, "sample_rate": sr})

        k = float(intensity)
        np_wav = wav.detach().cpu().numpy().astype(np.float32)
        out_batches = []
        nyq = max(1.0, sr * 0.5)

        for b in range(np_wav.shape[0]):
            ch_list = []
            for c in range(np_wav.shape[1]):
                s = np_wav[b, c].copy()
                if preset == "Bass Boost (Heavy)":
                    sos = signal.butter(2, min(0.95, 160.0 / nyq), btype="lowpass", output="sos")
                    low = signal.sosfilt(sos, s)
                    s = np.tanh((s + low * (4.0 * k)) * (1.0 + 1.5 * k))
                elif preset == "Meme Deep-Fry (Safe Limited)":
                    sos = signal.butter(2, min(0.95, 220.0 / nyq), btype="lowpass", output="sos")
                    low = signal.sosfilt(sos, s)
                    drive = 1.0 + 18.0 * k
                    s = np.tanh((s + low * (5.0 * k)) * drive) * 0.85
                elif preset == "Dramatic Slowed + Reverb":
                    factor = 1.0 + 0.28 * k
                    new_len = max(1, int(round(s.shape[0] * factor)))
                    idx = np.linspace(0, s.shape[0] - 1, new_len, dtype=np.float32)
                    s = np.interp(idx, np.arange(s.shape[0], dtype=np.float32), s).astype(np.float32)
                    # Multi-tap exponential hall reverb tail
                    tail_s = int(round(sr * (0.4 + 0.8 * k)))
                    padded = np.pad(s, (0, tail_s))
                    wet = np.zeros_like(padded)
                    for delay_ms, gain in [(43, 0.36), (89, 0.28), (151, 0.22), (241, 0.16), (367, 0.11)]:
                        d = int(round(sr * delay_ms / 1000.0))
                        if d < padded.shape[0]:
                            wet[d:] += padded[:-d] * (gain * k)
                    s = padded * (1.0 - 0.35 * k) + wet
                elif preset == "Chipmunk / Helium":
                    speed = 1.0 + 0.55 * k
                    new_len = max(1, int(round(s.shape[0] / speed)))
                    idx = np.linspace(0, s.shape[0] - 1, new_len, dtype=np.float32)
                    s = np.interp(idx, np.arange(s.shape[0], dtype=np.float32), s).astype(np.float32)
                elif preset == "Demon / Deep Voice":
                    speed = 1.0 - 0.32 * k
                    new_len = max(1, int(round(s.shape[0] / max(0.5, speed))))
                    idx = np.linspace(0, s.shape[0] - 1, new_len, dtype=np.float32)
                    s = np.interp(idx, np.arange(s.shape[0], dtype=np.float32), s).astype(np.float32)
                    sos = signal.butter(2, min(0.95, 180.0 / nyq), btype="lowpass", output="sos")
                    s = np.tanh(s + signal.sosfilt(sos, s) * (1.8 * k))
                elif preset == "Phone / Radio Lo-Fi":
                    lo = min(0.9, max(0.01, 320.0 / nyq))
                    hi = min(0.95, max(lo + 0.05, 3200.0 / nyq))
                    sos = signal.butter(3, [lo, hi], btype="bandpass", output="sos")
                    s = np.tanh(signal.sosfilt(sos, s) * (1.0 + 3.0 * k))

                peak = float(np.max(np.abs(s))) if s.size else 0.0
                if peak > 0.92:
                    s = s * (0.92 / peak)
                ch_list.append(s.astype(np.float32))
            out_batches.append(np.stack(ch_list, axis=0))

        out_t = torch.from_numpy(np.stack(out_batches, axis=0)).to(device=wav.device, dtype=torch.float32)
        return IO.NodeOutput({"waveform": out_t, "sample_rate": sr})


class MLXGameAudioLoopAndVariations(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXGameAudioLoopAndVariations",
            display_name="Game Audio Seamless Loop & SFX Variations",
            category="audio/mlx",
            description=(
                "Builds click-free equal-power seamless audio loops (BGM / ambience) and optionally exports "
                "randomized pitch/EQ/timbre SFX variations (.wav) so footsteps, hits, and spells never sound repetitive."
            ),
            inputs=[
                IO.Audio.Input("audio"),
                IO.Boolean.Input("make_seamless_loop", default=True),
                IO.Float.Input("crossfade_sec", default=0.5, min=0.02, max=4.0, step=0.02),
                IO.Int.Input(
                    "variation_count",
                    default=4,
                    min=0,
                    max=12,
                    step=1,
                    tooltip="Number of randomized SFX .wav variants to export (0 = skip export).",
                ),
                IO.Float.Input("pitch_jitter_semitones", default=1.25, min=0.0, max=6.0, step=0.05),
                IO.Float.Input("tone_jitter", default=0.25, min=0.0, max=1.0, step=0.05),
                IO.Int.Input("seed", default=42, min=0, max=2**31 - 1, control_after_generate=True),
                IO.String.Input("filename_prefix", default="game_audio/sfx"),
            ],
            outputs=[
                IO.Audio.Output(display_name="looped_audio"),
                IO.Audio.Output(display_name="variation_preview"),
                IO.String.Output(display_name="exported_paths"),
            ],
        )

    @classmethod
    def execute(
        cls,
        audio: dict,
        make_seamless_loop: bool,
        crossfade_sec: float,
        variation_count: int,
        pitch_jitter_semitones: float,
        tone_jitter: float,
        seed: int,
        filename_prefix: str,
    ) -> IO.NodeOutput:
        from scipy import signal

        wav = audio["waveform"].to(torch.float32)
        sr = int(audio["sample_rate"])
        if wav.ndim == 2:
            wav = wav.unsqueeze(0)
        x = wav[0].detach().cpu().numpy().astype(np.float32)  # (C, T)
        c, t = x.shape

        # 1. Equal-power tail-into-head crossfade loop
        if make_seamless_loop and t > 64:
            xf = max(16, min(t // 3, int(round(float(crossfade_sec) * sr))))
            body = x[:, :-xf].copy()
            tail = x[:, -xf:]
            theta = np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float32)[None, :]
            fade_in = np.sin(theta)
            fade_out = np.cos(theta)
            body[:, :xf] = body[:, :xf] * fade_in + tail * fade_out
            # Snap loop end to nearest zero-crossing on channel 0 within last 256 samples
            search_n = min(256, body.shape[1] // 4)
            if search_n > 4:
                seg = body[0, -search_n:]
                zc = np.where(np.diff(np.signbit(seg)))[0]
                if zc.size > 0:
                    cut = body.shape[1] - search_n + int(zc[-1]) + 1
                    body = body[:, :cut]
            looped = body
        else:
            looped = x.copy()

        peak = float(np.max(np.abs(looped))) if looped.size else 0.0
        if peak > 0.95:
            looped = looped * (0.95 / peak)

        # 2. Randomized SFX variations
        rng = np.random.default_rng(int(seed))
        nyq = max(1.0, sr * 0.5)
        saved_paths: list[str] = []
        preview_var = looped

        if int(variation_count) > 0:
            out_dir = folder_paths.get_output_directory()
            full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
            os.makedirs(full_folder, exist_ok=True)
            loop_path = os.path.join(full_folder, f"{base}_{counter:05d}_loop.wav")
            sf.write(loop_path, looped.T, sr, subtype="PCM_16")
            saved_paths.append(loop_path)

            for v_idx in range(int(variation_count)):
                semi = float(rng.uniform(-pitch_jitter_semitones, pitch_jitter_semitones))
                ratio = 2.0 ** (semi / 12.0)
                new_len = max(32, int(round(looped.shape[1] / ratio)))
                idx_grid = np.linspace(0.0, looped.shape[1] - 1, new_len, dtype=np.float32)
                src_grid = np.arange(looped.shape[1], dtype=np.float32)

                ch_out = []
                tilt = float(rng.uniform(-tone_jitter, tone_jitter))
                cutoff = float(rng.uniform(900.0, 3500.0))
                sos_lo = signal.butter(2, min(0.92, max(0.02, cutoff / nyq)), btype="lowpass", output="sos")
                gain = float(10.0 ** (rng.uniform(-1.5, 1.5) / 20.0))
                for ch in range(c):
                    s = np.interp(idx_grid, src_grid, looped[ch]).astype(np.float32)
                    if abs(tilt) > 1e-3:
                        lo = signal.sosfilt(sos_lo, s)
                        hi = s - lo
                        s = lo * (1.0 - 0.35 * tilt) + hi * (1.0 + 0.35 * tilt)
                    s = s * gain
                    ch_out.append(s.astype(np.float32))
                var_arr = np.stack(ch_out, axis=0)
                v_peak = float(np.max(np.abs(var_arr))) if var_arr.size else 0.0
                if v_peak > 0.95:
                    var_arr = var_arr * (0.95 / v_peak)
                var_path = os.path.join(full_folder, f"{base}_{counter:05d}_var{v_idx + 1:02d}.wav")
                sf.write(var_path, var_arr.T, sr, subtype="PCM_16")
                saved_paths.append(var_path)
                if v_idx == 0:
                    preview_var = var_arr

        return IO.NodeOutput(
            {"waveform": torch.from_numpy(looped).unsqueeze(0).to(wav.device), "sample_rate": sr},
            {"waveform": torch.from_numpy(preview_var).unsqueeze(0).to(wav.device), "sample_rate": sr},
            " | ".join(saved_paths),
        )


class MLXLipSyncVisemes(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXLipSyncVisemes",
            display_name="NPC Voice to ARKit / Oculus Lip-Sync Visemes",
            category="audio/mlx",
            description=(
                "Extracts per-frame Oculus/Rhubarb viseme cues and ARKit mouth blendshapes (jawOpen, mouthFunnel, "
                "mouthPucker, mouthSmile, mouthClose) from NPC dialogue audio for Unreal, Unity, Godot, or Three.js."
            ),
            inputs=[
                IO.Audio.Input("audio"),
                IO.Int.Input("fps", default=30, min=12, max=120, step=1),
                IO.Float.Input("sensitivity", default=1.0, min=0.2, max=3.0, step=0.1),
                IO.Float.Input("silence_threshold", default=0.04, min=0.005, max=0.25, step=0.005),
                IO.Boolean.Input("save_json", default=True),
                IO.String.Input("filename_prefix", default="game_audio/npc_lipsync"),
                IO.String.Input("transcript", default="", multiline=True, optional=True),
            ],
            outputs=[
                IO.String.Output(display_name="viseme_json"),
                IO.String.Output(display_name="json_path"),
                IO.Image.Output(display_name="timeline_preview"),
            ],
        )

    @classmethod
    def execute(
        cls,
        audio: dict,
        fps: int,
        sensitivity: float,
        silence_threshold: float,
        save_json: bool,
        filename_prefix: str,
        transcript: str = "",
    ) -> IO.NodeOutput:
        wav = audio["waveform"].to(torch.float32)
        sr = int(audio["sample_rate"])
        if wav.ndim == 2:
            wav = wav.unsqueeze(0)
        mono = wav[0].mean(dim=0).detach().cpu().numpy().astype(np.float32)
        duration = float(mono.shape[0]) / max(1, sr)
        n_frames = max(1, int(round(duration * int(fps))))
        hop = max(1, int(round(sr / int(fps))))
        win_len = max(256, min(2048, hop * 2))
        hann = np.hanning(win_len).astype(np.float32)
        freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)

        peak = float(np.max(np.abs(mono))) if mono.size else 1.0
        norm = mono / max(peak, 1e-6)

        frames_out = []
        rhubarb_cues = []
        prev_rms = 0.0
        cur_cue = None

        jaw_curve = np.zeros(n_frames, dtype=np.float32)
        pucker_curve = np.zeros(n_frames, dtype=np.float32)
        smile_curve = np.zeros(n_frames, dtype=np.float32)

        for fi in range(n_frames):
            center = int(round((fi + 0.5) * sr / int(fps)))
            start = max(0, center - win_len // 2)
            seg = norm[start : start + win_len]
            if seg.shape[0] < win_len:
                seg = np.pad(seg, (0, win_len - seg.shape[0]))
            rms = float(np.sqrt(np.mean(seg * seg)))
            spec = np.abs(np.fft.rfft(seg * hann))
            spec_sum = float(np.sum(spec)) + 1e-8

            low_e = float(np.sum(spec[(freqs >= 80) & (freqs < 750)])) / spec_sum
            mid_e = float(np.sum(spec[(freqs >= 750) & (freqs < 2600)])) / spec_sum
            high_e = float(np.sum(spec[freqs >= 2600])) / spec_sum

            energy = min(1.0, (rms / max(0.05, 0.35 / float(sensitivity))))
            onset = rms - prev_rms
            prev_rms = rms

            if rms < float(silence_threshold):
                viseme, rh = "sil", "X"
                jaw, funnel, pucker, smile, close = 0.0, 0.0, 0.0, 0.0, 0.9
            elif onset > 0.08 and low_e > 0.45:
                viseme, rh = "PP", "A"
                jaw, funnel, pucker, smile, close = 0.05, 0.0, 0.15, 0.0, 0.95
            elif high_e > 0.36:
                viseme, rh = "SS", "B"
                jaw, funnel, pucker, smile, close = 0.12 * energy, 0.05, 0.05, 0.45 * energy, 0.25
            elif low_e > 0.58 and mid_e < 0.25:
                viseme, rh = "ou", "F"
                jaw, funnel, pucker, smile, close = 0.32 * energy, 0.55 * energy, 0.85 * energy, 0.0, 0.0
            elif mid_e > 0.40:
                viseme, rh = "E", "C"
                jaw, funnel, pucker, smile, close = 0.48 * energy, 0.12 * energy, 0.05, 0.65 * energy, 0.0
            else:
                viseme, rh = "aa", "D"
                jaw, funnel, pucker, smile, close = 0.82 * energy, 0.28 * energy, 0.10, 0.15 * energy, 0.0

            jaw_curve[fi] = jaw
            pucker_curve[fi] = pucker
            smile_curve[fi] = smile

            t_sec = round(fi / float(fps), 4)
            frames_out.append(
                {
                    "frame": fi,
                    "t": t_sec,
                    "viseme": viseme,
                    "rhubarb": rh,
                    "arkit": {
                        "jawOpen": round(float(jaw), 4),
                        "mouthFunnel": round(float(funnel), 4),
                        "mouthPucker": round(float(pucker), 4),
                        "mouthSmileLeft": round(float(smile), 4),
                        "mouthSmileRight": round(float(smile), 4),
                        "mouthClose": round(float(close), 4),
                    },
                }
            )
            if cur_cue is None or cur_cue["value"] != rh:
                if cur_cue is not None:
                    cur_cue["end"] = t_sec
                    rhubarb_cues.append(cur_cue)
                cur_cue = {"start": t_sec, "end": round(duration, 4), "value": rh}

        if cur_cue is not None:
            cur_cue["end"] = round(duration, 4)
            rhubarb_cues.append(cur_cue)

        payload = {
            "fps": int(fps),
            "duration_sec": round(duration, 4),
            "frame_count": n_frames,
            "transcript": transcript.strip(),
            "rhubarb_cues": rhubarb_cues,
            "frames": frames_out,
        }
        json_str = json.dumps(payload, indent=2)

        saved_path = ""
        if save_json:
            out_dir = folder_paths.get_output_directory()
            full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
            os.makedirs(full_folder, exist_ok=True)
            saved_path = os.path.join(full_folder, f"{base}_{counter:05d}.json")
            with open(saved_path, "w", encoding="utf-8") as f:
                f.write(json_str)

        # Render compact 512x160 blendshape timeline preview
        pw, ph = 512, 160
        canvas = np.full((ph, pw, 3), 0.08, dtype=np.float32)
        xs = np.linspace(0, n_frames - 1, pw)
        for curve, col in (
            (jaw_curve, np.array([0.95, 0.35, 0.25], dtype=np.float32)),
            (pucker_curve, np.array([0.25, 0.70, 0.95], dtype=np.float32)),
            (smile_curve, np.array([0.30, 0.90, 0.45], dtype=np.float32)),
        ):
            ys = np.interp(xs, np.arange(n_frames), curve)
            for xi in range(pw):
                y0 = int(round((1.0 - np.clip(ys[xi], 0.0, 1.0)) * (ph - 16))) + 8
                canvas[max(0, y0 - 1) : min(ph, y0 + 2), xi] = col

        return IO.NodeOutput(json_str, saved_path, torch.from_numpy(canvas).unsqueeze(0))


class MLXAudioExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            MLXVoiceClone,
            MLXMusicGenerate,
            MLXSoundEffects,
            MLXVideoFoley,
            MLXAudioSeparate,
            MLXTranscribe,
            MLXAudioMix,
            MLXAudioFX,
            MLXGameAudioLoopAndVariations,
            MLXLipSyncVisemes,
        ]


async def comfy_entrypoint() -> MLXAudioExtension:
    return MLXAudioExtension()
