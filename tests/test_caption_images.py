"""Caption workflow tests without loading ML runtimes or weights."""

import json
import builtins
import runpy
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Never, Self

import pytest
from click.testing import CliRunner
from PIL import Image

import caption_images


def test_decode_only_generated_tokens_and_preserve_assistant_word():
    def decode(outputs: list[list[int]], skip_special_tokens: bool) -> list[str]:
        assert outputs == [[4, 5]]
        assert skip_special_tokens
        return [" A practitioner and an assistant hold a staff. "]

    processor = SimpleNamespace(batch_decode=decode)
    result = caption_images.decode_completion(processor, [[1, 2, 3, 4, 5]], 3)
    assert result == "A practitioner and an assistant hold a staff."


def test_pixel_budget_handles_processor_area_fields():
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(
            min_pixels=65536,
            max_pixels=16777216,
            size={"shortest_edge": 65536, "longest_edge": 16777216},
        )
    )
    caption_images.configure_pixel_budget(processor, 512 * 512)
    assert processor.image_processor.max_pixels == 512 * 512
    assert processor.image_processor.size["longest_edge"] == 512 * 512
    assert processor.image_processor.size["shortest_edge"] == 65536


def test_atomic_write_preserves_previous_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "captions.toml"
    path.write_bytes(b"original")

    def fail(*_args: object) -> Never:
        raise PermissionError("blocked")

    monkeypatch.setattr("pathlib.Path.replace", fail)
    with pytest.raises(PermissionError):
        caption_images.atomic_write(path, b"replacement")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_caption_resume_and_settings_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("tomli_w")
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("RGB", (100, 50), "red").save(folder / "photo.png")
    output = tmp_path / "nested" / "captions.toml"
    calls: list[tuple[tuple[int, int], int]] = []
    loads: list[dict[str, object]] = []

    def load(*_args: object, **kwargs: object) -> tuple[object, object, str]:
        loads.append(kwargs)
        return object(), object(), "cpu"

    def generate(
        _model: object,
        _processor: object,
        image: Image.Image,
        _device: str,
        _model_key: str,
        max_new_tokens: int,
    ) -> str:
        calls.append((image.size, max_new_tokens))
        return "A practitioner in a red gi."

    monkeypatch.setattr(caption_images, "load_model_and_processor", load)
    monkeypatch.setattr(caption_images, "generate_caption", generate)
    runner = CliRunner()
    base_args = [str(folder), "-o", str(output), "--backend", "transformers"]
    result = runner.invoke(caption_images.main, base_args)
    assert result.exit_code == 0, result.output
    assert calls == [((100, 50), 64)]
    assert len(loads) == 1
    data = tomllib.loads(output.read_text())
    assert data[folder.resolve().as_posix()]["photo.png"] == "A practitioner in a red gi."
    sidecar = folder / "photo.png.txt"
    sidecar.unlink()
    result = runner.invoke(caption_images.main, base_args)
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert len(loads) == 1
    assert sidecar.read_text() == "A practitioner in a red gi."
    result = runner.invoke(caption_images.main, base_args + ["--image-size", "512"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 2
    Image.new("RGB", (120, 60), "blue").save(folder / "photo.png")
    result = runner.invoke(caption_images.main, base_args + ["--image-size", "512"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 3
    assert json.loads(output.with_suffix(".toml.meta.json").read_text())


def test_new_qwen_model_keys_and_local_path(tmp_path: Path):
    assert "qwen35-0.8b" in caption_images.MODEL_CHOICES
    assert "qwen35-2b" in caption_images.MODEL_CHOICES
    assert (
        caption_images.resolve_model_path("qwen35-0.8b", "transformers", str(tmp_path)) == tmp_path
    )


def test_missing_model_not_downloaded(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Local model not found"):
        caption_images.load_model_and_processor(model_path=str(tmp_path / "missing"))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_explicit_device_overrides_automatic_mlx_backend(device: str):
    assert caption_images.resolve_backend("auto", "qwen3vl", device) == "transformers"


@pytest.mark.parametrize(
    "cuda,mps,expected", [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]
)
def test_device_selection(cuda: bool, mps: bool, expected: str):
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )
    assert caption_images.select_torch_device(torch, "auto") == expected


def test_quantization_rejected_off_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        caption_images.quantization_options("qwen3vl", "mps", "int4", None)


def test_transformers_loader_is_offline_and_uses_cpu_float32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    calls: dict[str, str | bool] = {}
    model_options: dict[str, object] = {}
    model = SimpleNamespace()

    def move_model(device: str) -> SimpleNamespace:
        calls["device"] = device
        return model

    model.to = move_model
    model.eval = lambda: calls.update(eval=True)
    processor = SimpleNamespace()

    def from_pretrained(path: str, **options: object) -> SimpleNamespace:
        model_options.update(options)
        assert path == str(tmp_path)
        return model

    def load_processor(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return processor

    runtime = SimpleNamespace(
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=from_pretrained),
        AutoProcessor=SimpleNamespace(from_pretrained=load_processor),
    )
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        float32="float32",
    )

    def load_module(name: str, _extra: str) -> SimpleNamespace:
        return torch if name == "torch" else runtime

    monkeypatch.setattr(caption_images, "load_optional_module", load_module)
    result = caption_images.load_model_and_processor(
        "qwen35-0.8b",
        backend="transformers",
        model_path=str(tmp_path),
    )
    assert result == (model, processor, "cpu")
    assert calls["device"] == "cpu"
    assert calls["eval"] is True
    assert model_options["dtype"] == "float32"
    assert model_options["local_files_only"] is True
    assert model_options["trust_remote_code"] is False
    assert "device_map" not in model_options


def test_qwen_inference_preserves_integer_ids_and_casts_pixels(monkeypatch: pytest.MonkeyPatch):
    from contextlib import nullcontext

    moves: dict[str, tuple[tuple[object, ...], dict[str, object]]] = {}

    class Tensor:
        shape = (1, 3)

        def __init__(self, name: str, floating: bool = False) -> None:
            self.name = name
            self.floating = floating

        def is_floating_point(self) -> bool:
            return self.floating

        def to(self, *args: object, **kwargs: object) -> Self:
            moves[self.name] = (args, kwargs)
            return self

    ids = Tensor("ids")
    pixels = Tensor("pixels", floating=True)

    class Processor:
        def apply_chat_template(self, _messages: object, **kwargs: object) -> str:
            assert kwargs["enable_thinking"] is False
            return "prompt"

        def __call__(self, **_kwargs: object) -> dict[str, Tensor]:
            return {"input_ids": ids, "pixel_values": pixels, "token_type_ids": Tensor("types")}

        def batch_decode(self, outputs: list[list[int]], **_kwargs: object) -> list[str]:
            assert outputs == [[4, 5]]
            return ["A practitioner and an assistant hold a staff."]

    def generate(**kwargs: object) -> list[list[int]]:
        assert kwargs["input_ids"] is ids
        assert "token_type_ids" not in kwargs
        assert kwargs["max_new_tokens"] == 64
        assert kwargs["do_sample"] is False
        return [[1, 2, 3, 4, 5]]

    def load_module(*_args: object) -> SimpleNamespace:
        return SimpleNamespace(inference_mode=nullcontext)

    monkeypatch.setattr(caption_images, "load_optional_module", load_module)
    result = caption_images.generate_caption(
        SimpleNamespace(dtype="float16", generate=generate),
        Processor(),
        Image.new("RGB", (10, 20)),
        "cuda",
    )
    assert result == "A practitioner and an assistant hold a staff."
    assert moves["ids"] == (("cuda",), {})
    assert moves["pixels"] == ((), {"device": "cuda", "dtype": "float16"})


def test_blip_caption_generation_uses_greedy_decoding(monkeypatch: pytest.MonkeyPatch):
    from contextlib import nullcontext

    class FakeInputs(dict[str, object]):
        def to(self, device: str, dtype: object) -> Self:
            self["device"] = device
            self["dtype"] = dtype
            return self

    class Processor:
        def __call__(self, *, images: Image.Image, return_tensors: str) -> FakeInputs:
            assert return_tensors == "pt"
            assert images.size == (16, 16)
            return FakeInputs(pixel_values="pixels")

        def decode(self, tokens: list[int], *, skip_special_tokens: bool) -> str:
            assert tokens == [10, 20]
            assert skip_special_tokens is True
            return "  two karate practitioners sparring  "

    def generate(**kwargs: object) -> list[list[int]]:
        assert kwargs["pixel_values"] == "pixels"
        assert kwargs["num_beams"] == 1
        assert kwargs["do_sample"] is False
        assert kwargs["max_new_tokens"] == 32
        return [[10, 20]]

    monkeypatch.setattr(
        caption_images,
        "load_optional_module",
        lambda *_args: SimpleNamespace(inference_mode=nullcontext),
    )
    caption = caption_images.generate_caption(
        SimpleNamespace(dtype="float32", generate=generate),
        Processor(),
        Image.new("RGB", (16, 16)),
        "cpu",
        model_key="blip",
        max_new_tokens=32,
    )
    assert caption == "two karate practitioners sparring"


def test_mlx_loader_and_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(caption_images.sys, "platform", "darwin")
    monkeypatch.setattr(caption_images.platform, "machine", lambda: "arm64")
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(min_pixels=65536, max_pixels=1000000)
    )
    model = SimpleNamespace(config={"model_type": "qwen3_vl"})

    def fake_load(path: str, *, trust_remote_code: bool) -> tuple[SimpleNamespace, SimpleNamespace]:
        assert path == str(tmp_path)
        assert trust_remote_code is False
        return model, processor

    def fake_generate(
        loaded_model: object,
        loaded_processor: object,
        prompt: str,
        *,
        image: list[Image.Image],
        max_tokens: int,
        temperature: float,
        verbose: bool,
    ) -> SimpleNamespace:
        assert loaded_model is model
        assert loaded_processor is processor
        assert prompt == "formatted-prompt"
        assert len(image) == 1
        assert max_tokens == 48
        assert temperature == 0.0
        assert verbose is False
        return SimpleNamespace(text=" A judoka grips a white lapel. ")

    def fake_module(name: str, _extra: str) -> SimpleNamespace:
        if name == "mlx_vlm":
            return SimpleNamespace(load=fake_load, generate=fake_generate)
        return SimpleNamespace(
            apply_chat_template=lambda *_args, **_kwargs: "formatted-prompt",
        )

    monkeypatch.setattr(caption_images, "load_optional_module", fake_module)
    loaded = caption_images.load_model_and_processor(
        "qwen3vl",
        backend="mlx",
        model_path=str(tmp_path),
        max_pixels=262144,
    )
    assert loaded == (model, processor, "mlx")
    assert processor.image_processor.max_pixels == 262144

    text = caption_images.generate_caption(
        model, processor, Image.new("RGB", (32, 32)), "mlx", max_new_tokens=48
    )
    assert text == "A judoka grips a white lapel."


def test_model_fingerprint_includes_weights_and_tokenizer_files(tmp_path: Path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "pytorch_model.bin").write_bytes(b"weights")
    (tmp_path / "tokenizer.model").write_bytes(b"spm")
    (tmp_path / "ignored.tmp").write_bytes(b"skip")
    names = [entry[0] for entry in caption_images.model_fingerprint(tmp_path)]
    assert names == ["config.json", "pytorch_model.bin", "tokenizer.model"]


def test_optional_dependency_and_backend_selection_errors(monkeypatch: pytest.MonkeyPatch):
    real_import = caption_images.importlib.import_module

    def fail_import(name: str) -> object:
        if name == "missing_runtime":
            raise ImportError("not installed")
        return real_import(name)

    monkeypatch.setattr(caption_images.importlib, "import_module", fail_import)
    with pytest.raises(RuntimeError, match="caption-mlx"):
        caption_images.load_optional_module("missing_runtime", "caption-mlx")

    monkeypatch.setattr(caption_images.sys, "platform", "darwin")
    monkeypatch.setattr(caption_images.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(caption_images.importlib.util, "find_spec", lambda _name: object())
    assert caption_images.resolve_backend("auto", "qwen3vl") == "mlx"
    assert caption_images.resolve_backend("auto", "blip") == "transformers"
    assert caption_images.resolve_backend("transformers", "qwen3vl") == "transformers"
    assert caption_images.resolve_backend("auto", "qwen3vl", "cpu") == "transformers"


def test_pixel_budget_ignores_unsupported_processors():
    caption_images.configure_pixel_budget(SimpleNamespace(), 100)
    processor = SimpleNamespace(image_processor=SimpleNamespace(max_pixels=200))
    caption_images.configure_pixel_budget(processor, 100)
    assert processor.image_processor.min_pixels == 100


def test_mlx_loader_rejects_unsupported_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(caption_images.sys, "platform", "linux")
    monkeypatch.setattr(caption_images.platform, "machine", lambda: "x86_64")
    with pytest.raises(ValueError, match="Apple Silicon"):
        caption_images.load_model_and_processor(
            backend="mlx", model_path=str(tmp_path)
        )

    monkeypatch.setattr(caption_images.sys, "platform", "darwin")
    monkeypatch.setattr(caption_images.platform, "machine", lambda: "arm64")
    with pytest.raises(ValueError, match="omit --quantize"):
        caption_images.load_model_and_processor(
            backend="mlx", device="cpu", model_path=str(tmp_path)
        )


def test_torch_dtype_and_quantization_validation(monkeypatch: pytest.MonkeyPatch):
    torch = SimpleNamespace(
        bfloat16="bf16",
        float16="f16",
        float32="f32",
        cuda=SimpleNamespace(is_bf16_supported=lambda: True),
    )
    assert caption_images.torch_dtype(torch, "cuda") == "bf16"
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert caption_images.torch_dtype(torch, "cuda") == "f16"
    assert caption_images.torch_dtype(torch, "mps") == "f16"
    assert caption_images.torch_dtype(torch, "cpu") == "f32"
    assert caption_images.quantization_options("qwen3vl", "cpu", "none", "f32") == {}

    monkeypatch.setattr(caption_images.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="Quantization requires"):
        caption_images.quantization_options("qwen3vl", "cuda", "int4", "f16")


def test_transformers_loader_rejects_quantized_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "config.json").write_text('{"quantization": {"bits": 4}}')
    monkeypatch.setattr(
        caption_images,
        "load_optional_module",
        lambda *_args: SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        ),
    )
    with pytest.raises(ValueError, match="MLX quantized weights"):
        caption_images._load_transformers("qwen3vl", tmp_path, "cpu", "none", 1024)


def test_quantization_options_build_bnb_configuration(monkeypatch: pytest.MonkeyPatch):
    config: dict[str, object] = {}

    class BitsAndBytesConfig:
        def __init__(self, **kwargs: object) -> None:
            config.update(kwargs)

    monkeypatch.setattr(caption_images.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(
        caption_images,
        "load_optional_module",
        lambda *_args: SimpleNamespace(BitsAndBytesConfig=BitsAndBytesConfig),
    )
    result = caption_images.quantization_options("qwen3vl", "cuda", "int4", "bf16")
    assert result["device_map"] == {"": "cuda"}
    assert config == {
        "load_in_4bit": True,
        "load_in_8bit": False,
        "bnb_4bit_compute_dtype": "bf16",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_quant_type": "nf4",
    }


def test_model_and_sidecar_paths():
    assert caption_images.resolve_model_path("qwen3vl", "mlx", None).name in {
        "Qwen3-VL-2B-Instruct-4bit",
        "Qwen3-VL-2B-Instruct",
    }
    image = Path("/images/nested/photo.jpg")
    assert caption_images.sidecar_path_for(image, Path("/images"), no_sidecar=True) is None
    assert caption_images.sidecar_path_for(
        image, Path("/images"), sidecar_dir="/captions"
    ) == Path("/captions/nested/photo.jpg.txt")


def _caption_cli_base(folder: Path, output: Path) -> list[str]:
    return [str(folder), "-o", str(output), "--backend", "transformers"]


def test_caption_cli_rejects_invalid_inputs_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    runner = CliRunner()
    folder = tmp_path / "images"
    folder.mkdir()
    output = tmp_path / "captions.toml"
    base = _caption_cli_base(folder, output)

    assert runner.invoke(caption_images.main, [str(folder), "-o", str(output), "--image-size", "1"]).exit_code == 2
    assert runner.invoke(caption_images.main, base).exit_code != 0
    Image.new("RGB", (10, 10)).save(folder / "photo.png")

    output.write_text("not = [valid")
    result = runner.invoke(caption_images.main, base)
    assert result.exit_code != 0 and "Cannot read existing captions" in result.output

    monkeypatch.setattr(caption_images, "load_model_and_processor", lambda *_a, **_k: (object(), object(), "cpu"))
    monkeypatch.setattr(caption_images, "generate_caption", lambda *_a, **_k: "caption")
    output.write_text(f'"{folder.resolve().as_posix()}" = 3\n')
    result = CliRunner().invoke(caption_images.main, base)
    assert result.exit_code != 0 and "must be a TOML table" in result.output


def test_caption_cli_reports_model_and_processing_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("RGB", (10, 10)).save(folder / "photo.png")
    output = tmp_path / "captions.txt"
    base = _caption_cli_base(folder, output)
    runner = CliRunner()

    def model_failure(*_args: object, **_kwargs: object) -> Never:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(caption_images, "load_model_and_processor", model_failure)
    result = runner.invoke(caption_images.main, base)
    assert result.exit_code != 0 and "model unavailable" in result.output

    monkeypatch.setattr(
        caption_images,
        "load_model_and_processor",
        lambda *_a, **_k: (object(), object(), "cpu"),
    )
    monkeypatch.setattr(caption_images, "generate_caption", lambda *_a, **_k: " ")
    result = runner.invoke(caption_images.main, base + ["--sidecar-dir", str(tmp_path / "sidecars")])
    assert result.exit_code != 0
    assert "empty caption" in result.output


def test_caption_cli_permission_failure_stops_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    folder = tmp_path / "images"
    folder.mkdir()
    image = folder / "photo.png"
    Image.new("RGB", (10, 10)).save(image)
    output = tmp_path / "captions.toml"
    monkeypatch.setattr(
        caption_images,
        "load_model_and_processor",
        lambda *_a, **_k: (object(), object(), "cpu"),
    )
    monkeypatch.setattr(caption_images, "generate_caption", lambda *_a, **_k: "caption")
    real_write = caption_images.atomic_write

    def write(path: Path, content: bytes) -> None:
        if path.suffix == ".txt":
            raise PermissionError("read only")
        real_write(path, content)

    monkeypatch.setattr(caption_images, "atomic_write", write)
    result = CliRunner().invoke(
        caption_images.main,
        _caption_cli_base(folder, output) + ["--sidecar-dir", str(tmp_path / "sidecars")],
    )
    assert result.exit_code == 1
    assert "Permission denied" in result.output


def test_optional_caption_dependency_import_fallback(monkeypatch: pytest.MonkeyPatch):
    real_import = builtins.__import__

    def without_tomli_w(name: str, *args: object, **kwargs: object) -> object:
        if name == "tomli_w":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_tomli_w)
    namespace = runpy.run_path(
        Path(caption_images.__file__), run_name="caption_images_without_optional_dependency"
    )
    assert namespace["tomli_w"] is None


def test_device_validation_and_blip_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: True),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        float32="f32",
    )
    with pytest.raises(ValueError, match="CUDA requested"):
        caption_images.select_torch_device(torch, "cuda")
    with pytest.raises(ValueError, match="MPS requested"):
        caption_images.select_torch_device(torch, "mps")

    (tmp_path / "config.json").write_text("{}")
    model = SimpleNamespace(to=lambda _device: model, eval=lambda: None)
    runtime = SimpleNamespace(
        BlipForConditionalGeneration=SimpleNamespace(
            from_pretrained=lambda *_args, **_kwargs: model
        ),
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object()),
    )
    monkeypatch.setattr(
        caption_images,
        "load_optional_module",
        lambda name, _extra: torch if name == "torch" else runtime,
    )
    loaded_model, _processor, device = caption_images._load_transformers(
        "blip", tmp_path, "cpu", "none", 1024
    )
    assert loaded_model is model
    assert device == "cpu"


def test_caption_cli_basic_validation_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    runner = CliRunner()
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("RGB", (10, 10)).save(folder / "photo.png")
    output = tmp_path / "captions.toml"
    base = _caption_cli_base(folder, output)

    assert runner.invoke(caption_images.main, base + ["--max-pixels", "10"]).exit_code == 2
    result = runner.invoke(
        caption_images.main, [str(tmp_path / "missing"), "-o", str(output)]
    )
    assert result.exit_code != 0 and "valid directory" in result.output
    monkeypatch.setattr(caption_images, "tomli_w", None)
    result = runner.invoke(caption_images.main, base)
    assert result.exit_code == 2 and "TOML output requires" in result.output


def test_sidecar_permission_message_without_custom_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("RGB", (10, 10)).save(folder / "photo.png")
    monkeypatch.setattr(
        caption_images,
        "load_model_and_processor",
        lambda *_a, **_k: (object(), object(), "cpu"),
    )
    monkeypatch.setattr(caption_images, "generate_caption", lambda *_a, **_k: "caption")
    real_write = caption_images.atomic_write

    def fail_sidecar(path: Path, content: bytes) -> None:
        if path.suffix == ".txt":
            raise PermissionError("read only")
        real_write(path, content)

    monkeypatch.setattr(caption_images, "atomic_write", fail_sidecar)
    result = CliRunner().invoke(
        caption_images.main, _caption_cli_base(folder, tmp_path / "captions.toml")
    )
    assert result.exit_code == 1
    assert "Or use --sidecar-dir" in result.output
