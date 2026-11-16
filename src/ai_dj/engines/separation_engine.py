from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import soundfile as sf
from ai_dj.errors import DJError, EngineUnavailableError


_MODEL_CACHE: Dict[str, Any] = {}


class SeparationEngine:
    def __init__(self, model_name: str = "htdemucs"):
        self.model_name = model_name
        self._model = None
        self._device = None
        self.last_device_used: Optional[str] = None
        self.fallback_occurred: bool = False

    @staticmethod
    def get_cached_model(model_name: str) -> Any:
        global _MODEL_CACHE
        if model_name not in _MODEL_CACHE:
            from demucs.pretrained import get_model
            model = get_model(model_name)
            model.eval()
            _MODEL_CACHE[model_name] = model
        return _MODEL_CACHE[model_name]

    @property
    def is_available(self) -> bool:
        try:
            import demucs
            import torch
            return True
        except ImportError:
            return False

    def get_status(self) -> Dict[str, Any]:
        avail = self.is_available
        device = "cpu"
        if avail:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
        return {
            "available": avail,
            "engine": "demucs",
            "model": self.model_name,
            "device": device,
            "stems_supported": ["vocals", "drums", "bass", "other"],
        }

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        stems: Optional[List[str]] = None,
        device: Optional[str] = None,
        format: str = "mp3",
        bit_rate_kbps: int = 320,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        overwrite: bool = False,
    ) -> Dict[str, Path]:
        if not self.is_available:
            raise EngineUnavailableError(
                engine_name="demucs",
                required_feature="neural stem source separation",
                install_command="pip install demucs torch torchaudio",
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        fmt = format.lower().lstrip(".")

        # Fast Output Caching: If stems already exist and are non-empty, return them instantly
        requested_stems = stems or ["vocals", "drums", "bass", "other"]
        if not overwrite:
            existing_stems: Dict[str, Path] = {}
            for s_name in requested_stems:
                cand_file = output_dir / f"{audio_path.stem}_{s_name}.{fmt}"
                short_file = output_dir / f"{s_name}.{fmt}"
                if cand_file.exists() and cand_file.stat().st_size > 1000:
                    existing_stems[s_name] = cand_file
                elif short_file.exists() and short_file.stat().st_size > 1000:
                    existing_stems[s_name] = short_file
            if len(existing_stems) == len(requested_stems):
                if progress_callback:
                    progress_callback(100.0, "All requested stems already generated and verified in cache.")
                self.last_device_used = "cache"
                return existing_stems
        try:
            import gc
            import os
            import torch
            import torchaudio
            from demucs.pretrained import get_model
            from demucs.apply import apply_model

            # Maximize CPU multithreading performance across all cores
            total_cores = os.cpu_count() or 4
            os.environ["OMP_NUM_THREADS"] = str(total_cores)
            os.environ["MKL_NUM_THREADS"] = str(total_cores)
            torch.set_num_threads(total_cores)
            try:
                torch.set_num_interop_threads(total_cores)
            except Exception:
                pass

            target_device = device
            if target_device is None or target_device == "auto":
                if torch.cuda.is_available():
                    target_device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    target_device = "mps"
                else:
                    target_device = "cpu"

            model = self.get_cached_model(self.model_name)

            # Load audio using torchaudio
            wav, sr = torchaudio.load(str(audio_path))
            if sr != model.samplerate:
                resampler = torchaudio.transforms.Resample(sr, model.samplerate)
                wav = resampler(wav)
                sr = model.samplerate

            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)
            elif wav.shape[0] > 2:
                wav = wav[:2]

            # Normalize audio for Demucs
            ref = wav.mean(0)
            norm_wav = (wav - ref.mean()) / ref.std()

            sources = None
            used_device = target_device
            self.fallback_occurred = False

            total_samples = norm_wav.shape[-1]

            def make_demucs_cb(dev_name: str):
                if not progress_callback:
                    return None
                def _cb(data: dict):
                    offset = data.get("segment_offset", 0)
                    state = data.get("state", "progress")
                    pct = min(99.0, max(1.0, (offset / max(1, total_samples)) * 100.0))
                    msg = f"Separating audio on {dev_name.upper()} ({pct:.0f}% complete)"
                    progress_callback(pct, msg)
                return _cb

            def run_inference(dev_name: str):
                if dev_name == "cpu":
                    # Guarantee all cores are utilized for PyTorch and OpenMP
                    torch.set_num_threads(total_cores)
                    # Optimize CPU speed: overlap 0.1 gives ~25-30% speedup with high fidelity
                    overlap = 0.1
                    shifts = 0
                else:
                    overlap = 0.25
                    shifts = 1
                model.to(dev_name)
                input_tensor = norm_wav.unsqueeze(0).to(dev_name)
                cb = make_demucs_cb(dev_name)
                with torch.no_grad():
                    res = apply_model(
                        model,
                        input_tensor,
                        shifts=shifts,
                        split=True,
                        overlap=overlap,
                        progress=False,
                        callback=cb,
                    )[0]
                return res

            if target_device == "cuda":
                try:
                    sources = run_inference("cuda")
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    err_msg = str(e).lower()
                    if "out of memory" in err_msg or "cuda" in err_msg or isinstance(e, torch.cuda.OutOfMemoryError):
                        # Force flush GPU memory cache
                        torch.cuda.empty_cache()
                        gc.collect()
                        self.fallback_occurred = True
                        used_device = "cpu"
                        if progress_callback:
                            progress_callback(5.0, f"CUDA OOM on GPU. Shifting to CPU across all {total_cores} cores...")
                        sources = run_inference("cpu")
                    else:
                        raise
            else:
                sources = run_inference(target_device)

            self.last_device_used = used_device

            # Rescale sources
            sources = sources * ref.std() + ref.mean()
            source_names = model.sources  # ['drums', 'bass', 'other', 'vocals']

            from ai_dj.export import export_audio_to_file

            fmt = format.lower().lstrip(".")
            results: Dict[str, Path] = {}
            for name, source in zip(source_names, sources):
                if stems and name not in stems:
                    continue
                out_file = output_dir / f"{audio_path.stem}_{name}.{fmt}"
                short_file = output_dir / f"{name}.{fmt}"
                source_cpu = source.cpu().numpy()

                export_audio_to_file(
                    source_cpu,
                    out_file,
                    sample_rate=sr,
                    audio_format=fmt,
                    bit_rate_kbps=bit_rate_kbps,
                    overwrite=True,
                )
                if out_file != short_file:
                    try:
                        if short_file.exists() or short_file.is_symlink():
                            short_file.unlink()
                        try:
                            short_file.symlink_to(out_file.name)
                        except (OSError, NotImplementedError):
                            import shutil
                            shutil.copyfile(str(out_file), str(short_file))
                    except Exception:
                        pass
                results[name] = out_file

            return results
        except Exception as e:
            raise DJError(
                code="STEM_SEPARATION_FAILED",
                message=f"Stem separation failed on '{audio_path}': {str(e)}",
                details={"audio_path": str(audio_path)},
            ) from e
