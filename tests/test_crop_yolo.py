"""Unit tests for YOLO cropper module."""

from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never

import pytest
from PIL import Image, ImageDraw

from crop_yolo import YOLOCropper
from lib.image_utils import prepare_crop
from lib.person_detection import Detection


class FakeDetector:
    def __init__(self, detections: Iterable[Detection] = ()) -> None:
        self.detections = list(detections)

    def detect(self, image: Image.Image) -> list[Detection]:
        return self.detections

    def get_available_classes(self) -> list[str]:
        return ["person", "car", "dog", "cat"]


@pytest.fixture(autouse=True)
def no_model_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    def factory(_model_path: str) -> FakeDetector:
        return FakeDetector()

    monkeypatch.setattr("crop_yolo.YOLODetector", factory)


class TestYOLOCropperInit:
    """Tests for YOLOCropper initialization."""

    def test_init_default_parameters(self):
        """Test initialization with default parameters."""
        cropper = YOLOCropper()
        assert cropper.crop_focus is None
        assert cropper.resolution == 512
        assert cropper.model is None

    def test_init_custom_crop_focus(self):
        """Test initialization with custom crop focus."""
        cropper = YOLOCropper(crop_focus="person")
        assert cropper.crop_focus == "person"
        assert cropper.resolution == 512

    def test_init_custom_resolution(self):
        """Test initialization with custom resolution."""
        cropper = YOLOCropper(resolution=768)
        assert cropper.resolution == 768
        assert cropper.crop_focus is None

    def test_init_all_parameters(self):
        """Test initialization with all parameters."""
        cropper = YOLOCropper(crop_focus="dog", resolution=256)
        assert cropper.crop_focus == "dog"
        assert cropper.resolution == 256

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"resolution": 0}, "dimensions"),
            ({"confidence": -0.1}, "Confidence"),
            ({"margin": float("inf")}, "margin"),
            ({"backend": "unknown"}, "Detector"),
            ({"backend": "deim", "crop_focus": "dog"}, "person only"),
            ({"output_format": "gif"}, "format"),
            ({"quality": 101}, "quality"),
        ],
    )
    def test_invalid_configuration(self, kwargs: dict[str, Any], message: str):
        with pytest.raises(ValueError, match=message):
            YOLOCropper(**kwargs)


class TestYOLOCropperAvailableClasses:
    """Tests for available classes method and YOLODetector adapter."""

    def test_get_available_classes_delegates_to_detector(self):
        """Test that get_available_classes returns the configured detector's class list."""
        cropper = YOLOCropper()
        classes = cropper.get_available_classes()
        assert classes == ["person", "car", "dog", "cat"]

    def test_yolo_detector_adapter_maps_boxes_and_names(self, monkeypatch: pytest.MonkeyPatch):
        """Test that YOLODetector extracts xyxy boxes, confidences, and class labels."""
        from types import SimpleNamespace

        from lib.person_detection import YOLODetector

        class FakeTensor:
            def __init__(self, values: list[float]) -> None:
                self._values = values

            def tolist(self) -> list[float]:
                return self._values

        box = SimpleNamespace(
            xyxy=[FakeTensor([10.5, 20.0, 110.5, 220.0])],
            conf=[0.875],
            cls=[0],
        )

        class FakeYOLO:
            def __init__(self, model_path: str) -> None:
                self.model_path = model_path
                self.names = {0: "person", 1: "bicycle"}

            def __call__(self, image: Image.Image, *, verbose: bool) -> list[SimpleNamespace]:
                assert verbose is False
                assert image.size == (200, 300)
                return [SimpleNamespace(boxes=[box])]

        monkeypatch.setattr(
            "lib.person_detection.importlib.import_module",
            lambda name: SimpleNamespace(YOLO=FakeYOLO),
        )
        detector = YOLODetector("custom.pt")
        assert detector.get_available_classes() == ["person", "bicycle"]
        detections = detector.detect(Image.new("RGB", (200, 300)))
        assert detections == [Detection((10.5, 20.0, 110.5, 220.0), 0.875, "person")]

    def test_yolo_import_error_is_actionable(self, monkeypatch: pytest.MonkeyPatch):
        from lib.person_detection import YOLODetector

        monkeypatch.setattr(
            "lib.person_detection.importlib.import_module",
            lambda _name: (_ for _ in ()).throw(ImportError("missing")),
        )
        with pytest.raises(RuntimeError, match="detector-yolo"):
            YOLODetector()


class TestYOLOCropperProcessImage:
    """Tests for image processing methods."""

    def test_process_image_returns_square(self):
        """Test that process_image returns a square image."""
        cropper = YOLOCropper(resolution=512)
        # Create a test image
        img = Image.new("RGB", (800, 600), color="red")

        result = cropper.process_image(img, skip_if_not_found=False)

        assert result is not None
        assert result.size == (512, 512)
        assert result.mode == "RGB"

    def test_process_image_wide_image(self):
        """Test processing a wide image."""
        cropper = YOLOCropper(resolution=256)
        img = Image.new("RGB", (1000, 500), color="green")

        result = cropper.process_image(img, skip_if_not_found=False)

        assert result is not None
        assert result.size == (256, 256)

    def test_process_image_tall_image(self):
        """Test processing a tall image."""
        cropper = YOLOCropper(resolution=256)
        img = Image.new("RGB", (500, 1000), color="blue")

        result = cropper.process_image(img, skip_if_not_found=False)

        assert result is not None
        assert result.size == (256, 256)

    def test_process_image_square_image(self):
        """Test processing a square image."""
        cropper = YOLOCropper(resolution=512)
        img = Image.new("RGB", (1000, 1000), color="yellow")

        result = cropper.process_image(img, skip_if_not_found=False)

        assert result is not None
        assert result.size == (512, 512)

    def test_process_image_skip_if_not_found_true(self):
        """Test that None is returned when object not found and skip_if_not_found=True."""
        cropper = YOLOCropper(crop_focus="nonexistent_object", resolution=512)
        img = Image.new("RGB", (800, 600), color="red")

        result = cropper.process_image(img, skip_if_not_found=True)

        assert result is None

    def test_process_image_skip_if_not_found_false(self):
        """Test that fallback is used when object not found and skip_if_not_found=False."""
        cropper = YOLOCropper(crop_focus="nonexistent_object", resolution=512)
        img = Image.new("RGB", (800, 600), color="red")

        result = cropper.process_image(img, skip_if_not_found=False)

        # Should use center crop as fallback
        assert result is not None
        assert result.size == (512, 512)


class TestYOLOCropperCenterCrops:
    """Test center-crop behavior through the public processing API."""

    def test_without_crop_focus(self):
        """No focus retains center cropping without a target requirement."""
        cropper = YOLOCropper(crop_focus=None)
        img = Image.new("RGB", (800, 600), color="red")

        result = cropper.process_image(img)
        assert result is not None
        assert result.size == (512, 512)

    def test_center_crop(self):
        """Center cropping preserves a square at the requested resolution."""
        cropper = YOLOCropper(resolution=600)
        img = Image.new("RGB", (800, 600), color="green")

        result = cropper.process_image(img)
        assert result is not None
        assert result.size == (600, 600)

    def test_portrait_center_crop(self):
        """Portrait images also produce the requested square."""
        cropper = YOLOCropper(resolution=600)
        img = Image.new("RGB", (600, 800), color="blue")

        result = cropper.process_image(img)
        assert result is not None
        assert result.size == (600, 600)


class TestYOLOCropperProcessFolder:
    """Tests for folder processing."""

    def test_process_folder_stats_structure(self, tmp_path: Path):
        """Test that process_folder returns correct stats structure."""
        input_path = tmp_path / "input"
        output_path = tmp_path / "output"
        input_path.mkdir()

        # Create test image
        img = Image.new("RGB", (800, 600), color="red")
        img.save(input_path / "test.jpg")

        cropper = YOLOCropper(resolution=512)
        stats = cropper.process_folder(str(input_path), str(output_path))

        assert "base_folder" in stats
        assert "output_folder" in stats
        assert "crop_focus" in stats
        assert "processed" in stats
        assert "skipped" in stats
        assert "failed" in stats

    def test_process_folder_creates_output_directory(self, tmp_path: Path):
        """Test that process_folder creates output directory."""
        input_path = tmp_path / "input"
        output_path = tmp_path / "output"
        input_path.mkdir()

        # Create test image
        img = Image.new("RGB", (800, 600), color="green")
        img.save(input_path / "test.jpg")

        cropper = YOLOCropper(resolution=512)
        cropper.process_folder(str(input_path), str(output_path))

        assert output_path.exists()
        assert output_path.is_dir()

    def test_same_stem_and_existing_outputs_are_not_overwritten(self, tmp_path: Path):
        input_path = tmp_path / "input"
        input_path.mkdir()
        for name in ("same.jpg", "same.png", "same.jpg.png"):
            Image.new("RGB", (10, 10), "red").save(input_path / name)
        cropper = YOLOCropper(resolution=16)
        output_path = tmp_path / "output"
        first = cropper.process_folder(input_path, output_path)
        second = cropper.process_folder(input_path, output_path)
        assert not first["failed"]
        assert not second["failed"]
        assert len(list(output_path.iterdir())) == 6

    def test_original_directory_rejected(self, tmp_path: Path):
        cropper = YOLOCropper()
        with pytest.raises(ValueError, match="must differ"):
            cropper.process_folder(tmp_path, tmp_path)


class TestPersonSelection:
    def test_largest_confident_person_selected_not_first_box(self):
        detector = FakeDetector(
            [
                Detection((0, 0, 10, 10), 0.99),
                Detection((20, 10, 80, 90), 0.8),
                Detection((0, 0, 100, 100), 0.1),
                Detection((0, 0, 100, 100), 0.99, "dog"),
                Detection((0, 0, float("nan"), 100), 0.99),
            ]
        )
        cropper = YOLOCropper(crop_focus="person", detector=detector)
        image = Image.new("RGB", (100, 100), "blue")
        ImageDraw.Draw(image).rectangle((20, 10, 79, 89), fill="red")
        result = cropper.process_image(image)
        assert result is not None
        expected = prepare_crop(image, (512, 512), (20, 10, 80, 90))
        assert result.tobytes() == expected.tobytes()

    def test_person_crop_uses_requested_rectangular_size(self):
        cropper = YOLOCropper(
            crop_focus="person",
            detector=FakeDetector([Detection((0, 0, 20, 80), 0.9)]),
            width=160,
            height=80,
            margin=0,
        )
        result = cropper.process_image(Image.new("RGB", (20, 80), "red"))
        assert result is not None
        assert result.size == (160, 80)
        assert result.getpixel((0, 40)) == (255, 255, 255)

    def test_center_crop_does_not_load_detector(self, monkeypatch: pytest.MonkeyPatch):
        def fail(*_args: object) -> Never:
            raise AssertionError("Detector must not be loaded")

        monkeypatch.setattr("crop_yolo.YOLODetector", fail)
        result = YOLOCropper().process_image(Image.new("RGB", (20, 80)))
        assert result is not None
        assert result.size == (512, 512)

    def test_deim_requires_explicit_model(self):
        cropper = YOLOCropper(crop_focus="person", backend="deim")
        image = Image.new("RGB", (10, 10))
        with pytest.raises(ValueError, match="requires --model"):
            cropper.process_image(image)

        class NamedDetector:
            model = "loaded"

            def detect(self, _image: Image.Image) -> list[Detection]:
                return []

            def get_available_classes(self) -> list[str]:
                return ["person"]

        assert YOLOCropper(detector=NamedDetector()).model == "loaded"

    def test_internal_selection_helpers_handle_absent_focus(self):
        cropper = YOLOCropper()
        assert cropper._select_target(Image.new("RGB", (10, 10))) is None
        assert cropper._content_aware_crop(Image.new("RGB", (10, 10))) is None


class TestDEIMDetector:
    def test_preprocessing_and_original_coordinate_mapping(self):
        from types import SimpleNamespace

        np = pytest.importorskip("numpy")
        from lib.person_detection import DEIMDetector

        class Session:
            def get_inputs(self) -> list[SimpleNamespace]:
                return [
                    SimpleNamespace(name="images", shape=["N", 3, 100, 100], type="tensor(float)"),
                    SimpleNamespace(name="orig_target_sizes", type="tensor(int64)"),
                ]

            def get_outputs(self) -> list[SimpleNamespace]:
                return [SimpleNamespace(name=name) for name in ("scores", "boxes", "labels")]

            def run(self, names: list[str], inputs: dict[str, Any]) -> tuple[Any, Any, Any]:
                assert names == ["labels", "boxes", "scores"]
                pixels = inputs["images"]
                assert pixels.shape == (1, 3, 100, 100)
                assert pixels.dtype == np.float32
                assert pixels.flags.c_contiguous
                assert pixels[0, 0, 50, 50] == 1
                assert pixels[0, 1, 50, 50] == 0
                assert pixels[0, 0, 0, 50] == 0
                assert inputs["orig_target_sizes"].dtype == np.int64
                assert inputs["orig_target_sizes"].tolist() == [[100, 100]]
                return (
                    np.array([[0, 1, 0, 0]]),
                    np.array(
                        [
                            [
                                [10, 30, 90, 70],
                                [0, 25, 100, 75],
                                [0, 0, 0, 0],
                                [0, 0, float("nan"), 10],
                            ]
                        ]
                    ),
                    np.array([[0.9, 0.99, 0.8, 0.7]]),
                )

        detector = DEIMDetector("unused.onnx", session=Session())
        detections = detector.detect(Image.new("RGB", (200, 100), "red"))
        assert len(detections) == 1
        assert detections[0].box == (20, 10, 180, 90)
        assert detections[0].label == "person"

    def test_non_divisible_aspect_ratio_coordinate_restoration(self):
        from types import SimpleNamespace

        np = pytest.importorskip("numpy")
        from lib.person_detection import DEIMDetector

        class Session:
            def get_inputs(self) -> list[SimpleNamespace]:
                return [
                    SimpleNamespace(name="images", shape=["N", 3, 100, 100], type="tensor(float)"),
                    SimpleNamespace(name="orig_target_sizes", type="tensor(int64)"),
                ]

            def get_outputs(self) -> list[SimpleNamespace]:
                return [SimpleNamespace(name=name) for name in ("scores", "boxes", "labels")]

            def run(self, _names: list[str], _inputs: dict[str, Any]) -> tuple[Any, Any, Any]:
                # 333x100 resized into 100x100 -> resized_size=(100, 30), padding=(0, 35)
                return (
                    np.array([[0]]),
                    np.array([[[0.0, 35.0, 100.0, 65.0]]]),
                    np.array([[0.95]]),
                )

        detector = DEIMDetector("unused.onnx", session=Session())
        detections = detector.detect(Image.new("RGB", (333, 100), "red"))
        assert len(detections) == 1
        assert detections[0].box == pytest.approx((0.0, 0.0, 333.0, 100.0))

    def test_model_contract_rejected(self):
        from types import SimpleNamespace

        pytest.importorskip("numpy")
        from lib.person_detection import DEIMDetector

        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="wrong")])
        with pytest.raises(ValueError, match="deployment inputs"):
            DEIMDetector("unused.onnx", session=session)

    @pytest.mark.parametrize(
        ("images", "outputs", "message"),
        [
            (
                [
                    SimpleNamespace(name="images", shape=[1, 3, 0, 0], type="tensor(float)"),
                    SimpleNamespace(name="orig_target_sizes", type="tensor(int64)"),
                ],
                [],
                "fixed square",
            ),
            (
                [
                    SimpleNamespace(name="images", shape=[1, 3, 100, 100], type="tensor(double)"),
                    SimpleNamespace(name="orig_target_sizes", type="tensor(int64)"),
                ],
                [],
                "FP32",
            ),
            (
                [
                    SimpleNamespace(name="images", shape=[1, 3, 100, 100], type="tensor(float)"),
                    SimpleNamespace(name="orig_target_sizes", type="tensor(int32)"),
                ],
                [],
                "int64",
            ),
            (
                [
                    SimpleNamespace(name="images", shape=[1, 3, 100, 100], type="tensor(float)"),
                    SimpleNamespace(name="orig_target_sizes", type="tensor(int64)"),
                ],
                [SimpleNamespace(name="other")],
                "deployment outputs",
            ),
        ],
    )
    def test_model_io_contract_errors(
        self, images: list[SimpleNamespace], outputs: list[SimpleNamespace], message: str
    ):
        pytest.importorskip("numpy")
        from lib.person_detection import DEIMDetector

        session = SimpleNamespace(
            get_inputs=lambda: images,
            get_outputs=lambda: outputs,
        )
        with pytest.raises(ValueError, match=message):
            DEIMDetector("unused.onnx", session=session)

    def test_optional_runtime_errors_and_classes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import builtins

        from lib.person_detection import DEIMDetector

        real_import = builtins.__import__

        def without_numpy(name: str, *args: object, **kwargs: object) -> object:
            if name == "numpy":
                raise ImportError("missing")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", without_numpy)
        with pytest.raises(RuntimeError, match="detector-onnx"):
            DEIMDetector(tmp_path / "model.onnx")
        monkeypatch.setattr(builtins, "__import__", real_import)

        path = tmp_path / "model.onnx"
        path.write_bytes(b"onnx")
        monkeypatch.setattr(
            "lib.person_detection.importlib.import_module",
            lambda _name: (_ for _ in ()).throw(ImportError("missing")),
        )
        with pytest.raises(RuntimeError, match="detector-onnx"):
            DEIMDetector(path)

        detector = object.__new__(DEIMDetector)
        assert detector.get_available_classes() == ["person"]

    def test_missing_model_is_not_downloaded(self, tmp_path: Path):
        pytest.importorskip("numpy")
        from lib.person_detection import DEIMDetector

        with pytest.raises(FileNotFoundError, match="not found"):
            DEIMDetector(tmp_path / "missing.onnx")

    def test_real_onnx_runtime_contract(self, tmp_path: Path):
        np = pytest.importorskip("numpy")
        onnx = pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")
        tensor_proto = onnx.TensorProto
        helper = onnx.helper
        numpy_helper = onnx.numpy_helper

        from lib.person_detection import DEIMDetector

        inputs = [
            helper.make_tensor_value_info("images", tensor_proto.FLOAT, [1, 3, 100, 100]),
            helper.make_tensor_value_info("orig_target_sizes", tensor_proto.INT64, [1, 2]),
        ]
        values = {
            "labels": np.array([[0]], dtype=np.int64),
            "boxes": np.array([[[10, 30, 90, 70]]], dtype=np.float32),
            "scores": np.array([[0.9]], dtype=np.float32),
        }
        nodes = [
            helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value))
            for name, value in values.items()
        ]
        outputs = [
            helper.make_tensor_value_info(
                name,
                tensor_proto.INT64 if name == "labels" else tensor_proto.FLOAT,
                list(value.shape),
            )
            for name, value in values.items()
        ]
        graph = helper.make_graph(nodes, "detector-contract", inputs, outputs)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        path = tmp_path / "contract.onnx"
        onnx.save(model, path)
        result = DEIMDetector(path).detect(Image.new("RGB", (200, 100), "red"))
        assert len(result) == 1
        assert result[0].box == (20, 10, 180, 90)


def test_crop_cli_rectangular_png_without_ml(tmp_path: Path):
    from click.testing import CliRunner

    from crop_yolo import main

    input_path = tmp_path / "input"
    input_path.mkdir()
    Image.new("RGB", (80, 100), "red").save(input_path / "photo.jpg")
    output_path = tmp_path / "output"
    result = CliRunner().invoke(
        main,
        [
            "--input-dir",
            str(input_path),
            "--output-dir",
            str(output_path),
            "--width",
            "64",
            "--height",
            "96",
            "--format",
            "png",
        ],
    )
    assert result.exit_code == 0, result.output
    with Image.open(output_path / "photo.png") as image:
        assert image.size == (64, 96)
        assert image.format == "PNG"


def test_crop_cli_list_classes_and_stats_protection(tmp_path: Path):
    import json

    from click.testing import CliRunner

    from crop_yolo import main

    runner = CliRunner()
    list_result = runner.invoke(main, ["--list-classes"])
    assert list_result.exit_code == 0, list_result.output
    assert "person" in list_result.output

    input_path = tmp_path / "input"
    input_path.mkdir()
    existing_image = input_path / "photo.jpg"
    Image.new("RGB", (64, 64), "red").save(existing_image)
    output_path = tmp_path / "output"

    blocked = runner.invoke(
        main,
        [
            "--input-dir",
            str(input_path),
            "--output-dir",
            str(output_path),
            "--stats",
            str(existing_image),
        ],
    )
    assert blocked.exit_code != 0
    assert "must not overwrite" in blocked.output

    stats_file = tmp_path / "stats.json"
    fallback_result = runner.invoke(
        main,
        [
            "--input-dir",
            str(input_path),
            "--output-dir",
            str(output_path),
            "--crop-focus",
            "person",
            "--fallback-center",
            "--stats",
            str(stats_file),
        ],
    )
    assert fallback_result.exit_code == 0, fallback_result.output
    saved_stats = json.loads(stats_file.read_text(encoding="utf-8"))
    assert saved_stats["processed"] == [str(existing_image.resolve())]


def test_process_folder_records_skips_failures_and_cli_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from click.testing import CliRunner

    from crop_yolo import main

    input_path = tmp_path / "input"
    input_path.mkdir()
    image_path = input_path / "broken.jpg"
    image_path.write_bytes(b"not an image")
    cropper = YOLOCropper()
    stats = cropper.process_folder(input_path, tmp_path / "output")
    assert stats["failed"] == [str(image_path.resolve())]

    cropper = YOLOCropper(crop_focus="person", detector=FakeDetector())
    valid_path = input_path / "valid.png"
    Image.new("RGB", (10, 10)).save(valid_path)
    stats = cropper.process_folder(input_path, tmp_path / "skip-output")
    assert str(valid_path.resolve()) in stats["skipped"]

    monkeypatch.setattr(
        "crop_yolo.YOLOCropper",
        lambda **_kwargs: (_ for _ in ()).throw(ValueError("bad config")),
    )
    result = CliRunner().invoke(main, [])
    assert result.exit_code != 0 and "bad config" in result.output

    class BrokenCropper:
        output_size = (1, 1)
        output_format = "jpeg"
        quality = 85

        def process_folder(self, *_args: object) -> Never:
            raise RuntimeError("processing failed")

    monkeypatch.setattr("crop_yolo.YOLOCropper", lambda **_kwargs: BrokenCropper())
    result = CliRunner().invoke(
        main, ["--input-dir", str(input_path), "--output-dir", str(tmp_path / "out")]
    )
    assert result.exit_code != 0 and "processing failed" in result.output


def test_crop_cli_reports_missing_directories_and_failed_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from click.testing import CliRunner

    from crop_yolo import main

    runner = CliRunner()
    result = runner.invoke(main, [])
    assert result.exit_code != 0 and "required" in result.output

    class FailedCropper:
        output_size = (1, 1)
        output_format = "jpeg"
        quality = 85

        def process_folder(self, *_args: object) -> dict[str, list[str]]:
            return {"processed": [], "skipped": [], "failed": ["image"]}

    monkeypatch.setattr("crop_yolo.YOLOCropper", lambda **_kwargs: FailedCropper())
    input_path = tmp_path / "input"
    input_path.mkdir()
    result = runner.invoke(
        main, ["--input-dir", str(input_path), "--output-dir", str(tmp_path / "output")]
    )
    assert result.exit_code != 0 and "Failed to process 1 image" in result.output


def test_crop_cli_list_class_and_deim_initialization_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from click.testing import CliRunner

    from crop_yolo import main

    class NoClasses:
        def get_available_classes(self) -> list[str]:
            raise RuntimeError("detector unavailable")

    monkeypatch.setattr("crop_yolo.YOLOCropper", lambda **_kwargs: NoClasses())
    result = CliRunner().invoke(main, ["--list-classes"])
    assert result.exit_code != 0 and "detector unavailable" in result.output

    monkeypatch.setattr(
        "crop_yolo.DEIMDetector", lambda _path: SimpleNamespace(model="deim")
    )
    cropper = YOLOCropper(crop_focus="person", backend="deim", model_path=str(tmp_path / "x"))
    assert cropper._get_detector().model == "deim"


def test_optional_heif_import_fallback(monkeypatch: pytest.MonkeyPatch):
    import builtins
    import runpy

    import lib.image_utils as image_utils

    real_import = builtins.__import__

    def without_heif(name: str, *args: object, **kwargs: object) -> object:
        if name == "pillow_heif":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_heif)
    runpy.run_path(Path(image_utils.__file__), run_name="image_utils_without_heif")
