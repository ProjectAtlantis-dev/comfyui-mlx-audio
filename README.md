# ComfyUI-MLX-Audio

Native Apple Silicon (Metal / MLX) voice cloning, text-to-speech, full-song music generation, and two-track audio mixing inside ComfyUI — powered by [`mlx-audio`](https://github.com/Blaizzy/mlx-audio).

## Nodes

### `MLX Voice Clone / TTS` (`MLXVoiceClone`)
Switchable dropdown for native Apple Metal TTS and zero-shot voice cloning:
- **Qwen3-TTS 1.7B Base (8-bit MLX)** (`mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit`) — ICL voice cloning with `ref_audio` + `ref_text` (or speaker-embedding clone with `ref_audio` only), 24 kHz.
- **VoxCPM 2 (8-bit MLX, 48kHz)** (`mlx-community/VoxCPM2-8bit`) — native 48 kHz studio quality; supports reference cloning (`ref_audio`), continuation cloning (`ref_audio` + `ref_text`), and voice design via `instruct`.
- **OmniVoice (Local MLX)** — loads local `models/omnivoice/k2-fsa--OmniVoice` (600+ languages), supports voice cloning (`ref_audio`) and style `instruct`.
- Supports any compatible `mlx-audio` HuggingFace repo or local folder under `models/` via `custom_model`.
- `unload_after=True` (default) frees MLX Metal cache after each run so video/image nodes have full unified memory.

### `MLX Music Generate (MiniMax 3)` (`MLXMusicGenerate`)
- Runs **MiniMax Music 3 (8-bit MLX)** (`mlx-community/MiniMax-Music3-8bit`) natively on Apple Metal.
- Generates 44.1 kHz stereo music from 5s up to 360s.
- Use `[instrumental]` in `lyrics` for instrumental tracks, or `[Verse]` / `[Chorus]` section tags for vocals.

### `MLX Sound Effects (MOSS v2 / Stable Audio 3)` (`MLXSoundEffects`)
- **MOSS-SoundEffect v2.0 (BF16 MLX, 48 kHz)** (`mlx-community/MOSS-SoundEffect-v2.0-bf16`) — 1.3B continuous-latent DiT + Qwen3 text encoder + 48 kHz DAC VAE for crisp natural-language SFX (up to 30s). Requires optional `moss-sfx-mlx`:
  ```bash
  pip install --no-deps https://github.com/xocialize/moss-soundeffect-mlx/archive/refs/heads/main.tar.gz
  ```
- **Stable Audio 3 Medium (MLX, 44.1 kHz stereo)** (`mlx-community/stable-audio-3-medium`) — 1.4B stereo flow-matching model for soundscapes and ambient loops (built into `mlx-audio`).

### `MLX Video Foley / SFX (HunyuanVideo-Foley XXL)` (`MLXVideoFoley`)
- Runs **HunyuanVideo-Foley XXL (8-bit MLX, 48 kHz)** (`mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit`) natively on Apple Metal via `mlx-audio`.
- Reads input ComfyUI `VIDEO` frames with SigLIP2 + Synchformer + CLAP and generates frame-synchronized 48 kHz sound effects, automatically windowing & crossfading videos longer than 15s.

### `MLX Stem Split & Voice Denoise` (`MLXAudioSeparate`)
- **Stem Split: Vocals + Instrumental (Mel-Band RoFormer, 44.1kHz)** (`mlx-community/mel-roformer-kim-vocal-2-mlx`) — overlapping 8s chunked separation with 2s crossfade; outputs clean **Vocals** (`primary`) and **Instrumental** (`secondary`).
- **Voice Denoise / Isolate (DeepFilterNet v3, 48kHz)** (`mlx-community/DeepFilterNet-mlx`) — removes background noise/hiss from recorded voiceovers before voice cloning or lipsync; outputs **Clean Speech** (`primary`) and **Removed Noise** (`secondary`).

### `MLX Whisper Transcribe & Captions` (`MLXTranscribe`)
- Runs **Whisper Large v3 Turbo (MLX)** (`mlx-community/whisper-large-v3-turbo-asr-8bit`) natively on Apple Metal.
- Outputs plain `text` (also ideal for `MLXVoiceClone.ref_text`), word-wrapped commercial `.srt` subtitles (`max_chars_per_caption`), and structured `segments_json` word/segment timestamps.

### `Audio Mix (Two Tracks)` (`MLXAudioMix`)
- Mixes any two ComfyUI `AUDIO` tracks (e.g., cloned voiceover + generated music, or original video dialogue + generated foley).
- Independent dB gains (`gain_a_db`, `gain_b_db`), Track B start offset (`offset_b_seconds`), automatic resampling and mono-to-stereo matching, length/loop modes (`longest`, `match_a`, `shortest`, `loop_b_to_a`), anti-clip peak normalization, and graceful pass-through if one input track is silent/empty.
- **Commercial Auto-Ducking (`auto_duck_db`)**: sidechain-ducks Track B (music bed) automatically whenever Track A (voiceover) speaks (`-8` to `-12 dB` recommended, 30ms lookahead + smooth `duck_release_ms` swell-back).
- **Broadcast Loudness Mastering (`master_lufs`)**: ITU-R BS.1770-4 integrated LUFS normalization (`-14 LUFS` YouTube/Social/Web, `-16 LUFS` Podcast/Mobile, `-24 LKFS` TV/Broadcast) with `-1.0 dBTP` soft true-peak ceiling.

### `Audio Meme FX` (`MLXAudioFX`)
- Comedic and creative audio presets with safe peak limiting (`<= 0.92`): **Bass Boost (Heavy)**, **Meme Deep-Fry (Safe Limited)**, **Dramatic Slowed + Reverb**, **Chipmunk / Helium**, **Demon / Deep Voice**, and **Phone / Radio Lo-Fi**.

### `Game Audio Seamless Loop & SFX Variations` (`MLXGameAudioLoopAndVariations`)
- Equal-power tail-into-head crossfade + zero-crossing snap for **click-free seamless game loops** (BGM & ambient beds).
- Batch-exports randomized pitch/EQ/gain **SFX `.wav` variations** (`1–12` variants) into `ComfyUI/output/game_audio/` so footsteps, hits, and impacts never sound repetitive.

### `NPC Voice to ARKit / Oculus Lip-Sync Visemes` (`MLXLipSyncVisemes`)
- Extracts per-frame **Oculus / Rhubarb viseme cues** and **ARKit mouth blendshapes** (`jawOpen`, `mouthFunnel`, `mouthPucker`, `mouthSmileLeft/Right`, `mouthClose`) from NPC voice audio (`30` or `60 fps`), exports engine-ready `.json`, and outputs a color-coded visual timeline preview.

## Best-Practice Settings by Model

| Model | Output | Recommended Inputs | Key Settings | Ignored Settings |
| --- | --- | --- | --- | --- |
| **Qwen3-TTS 1.7B Base** | 24 kHz mono | Clean 3–10s `ref_audio` + exact `ref_text` (enables ICL mode) | `temperature`: `0.7–0.9` (`0.7` steadier, `0.9` more expressive); `language`: `auto` or explicit | `steps`, `cfg`, `instruct` (autoregressive; uses checkpoint defaults `top_k=50`, `rep_penalty=1.5` in ICL) |
| **VoxCPM 2 (8-bit MLX)** | 48 kHz mono | `ref_audio` (clone), `ref_audio` + `ref_text` (continuation), or `instruct` with no `ref_audio` (voice design) | `steps`: `0` (auto = `10`, or `10–15` for max clarity); `cfg`: `2.0` (keep `>= 2.0`) | `temperature`, `language` |
| **OmniVoice (Local MLX)** | 24 kHz mono | 3–10s `ref_audio` (+ optional `ref_text`) and/or `instruct` | `steps`: `0` (auto = `32`, or `16–32`); `cfg`: `2.0`; `language`: `auto` or code (`en`, `es`, `ja`, etc.) | `temperature` |
| **MiniMax Music 3** | 44.1 kHz stereo | Detailed `caption` (genre, instruments, mood, BPM) + `lyrics` (`[instrumental]` or `[Verse]`/`[Chorus]` tags) | `steps`: `25–30` final (`12–16` drafts); `duration`: `30–60s` for fast iteration (up to `360s`) | — |
| **MOSS-SoundEffect v2.0** | 48 kHz mono | Natural-language SFX description (materials, action, room acoustics, mic distance) | `steps`: `0` (auto = `60`; use `80–100` for max fidelity); `cfg_scale`: `0` (auto = `4.0`); `duration`: `1–30s` | — |
| **Stable Audio 3 Medium** | 44.1 kHz stereo | Freesound-style metadata prompt: `TrackType: SFX, <source>, <action>, <room/mic>` | `steps`: `0` (auto = `8`); `cfg_scale`: `0` (auto = `1.0`, or `3–5` with `negative_prompt`) | — |
| **HunyuanVideo-Foley XXL** | 48 kHz mono | Input `VIDEO` + optional guidance `prompt` | `steps`: `50` (`25–30` draft); `guidance`: `4.5`; `solver`: `euler`; `negative_prompt`: `"noisy, harsh, distorted, muffled, music"` | — |
| **Mel-Band RoFormer** | 44.1 kHz stereo | Any music mix (`audio`) | Automatic 8s chunking + 2s crossfade (`primary` = vocals, `secondary` = instrumental) | — |
| **DeepFilterNet v3** | 48 kHz | Noisy voiceover / dialogue (`audio`) | Automatic 48 kHz resampling (`primary` = clean speech, `secondary` = noise) | — |
| **Whisper Large v3 Turbo** | Text + SRT + JSON | Voiceover / dialogue (`audio`) + optional brand `initial_prompt` | `max_chars_per_caption`: `24–28` (9:16 social) or `42` (16:9); `language`: `auto` or ISO code | — |

> Tip: Leave `unload_after = true` so MLX releases unified Metal memory immediately after each generation before running video or other audio models.

## Requirements

- Apple Silicon Mac (M1 / M2 / M3 / M4 series) with macOS Metal support
- ComfyUI with V3 node support (`comfy_api.latest`)
- Python packages:

```bash
pip install -r requirements.txt
```

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ProjectAtlantis-dev/comfyui-mlx-audio.git
pip install -r comfyui-mlx-audio/requirements.txt
```

Restart ComfyUI. Ready-to-use workflows are included in `example_workflows/`.

## Credits

- [`Blaizzy/mlx-audio`](https://github.com/Blaizzy/mlx-audio) — MLX audio inference backend
- [`xocialize/moss-soundeffect-mlx`](https://github.com/xocialize/moss-soundeffect-mlx) — MLX inference backend for MOSS-SoundEffect v2.0
