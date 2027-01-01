"""Windows native integration through Engine. Requires the fixtures in README."""

import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import iree.runtime as runtime
import numpy as np
from iree.compiler import compile_str

from native_engines import Asset, Cancelled, Engine, Operation, Processor, Request, ResultMode, Unsupported
from native_engines.backends.iree import IreeBackend
from native_engines.backends.llama import LlamaBackend
from native_engines.backends.whisper import WhisperBackend


ROOT = Path(os.environ.get("NATIVE_ENGINE_FIXTURES", ".work/models")).resolve()
TEXT = Operation(Processor.TEXT, "generate")
AUDIO = Operation(Processor.AUDIO, "understand")
VECTOR = Operation(Processor.MULTIMODAL_VECTOR, "embed")
INFER = Operation(Processor.INFERENCE, "infer")
LLAMA_OPTIONS = {"n_ctx": 128, "n_threads": 2, "verbose": False}


class NativeTests(unittest.TestCase):
    def test_llama_model_switch_parameter_mapping_and_all_modes(self):
        model = ROOT / "stories15M-q4_0.gguf"
        alternate = ROOT / "stories260K.gguf"
        engine = Engine({"llama": LlamaBackend()}, [
            Asset("a", "llama", model, {TEXT: "completion"}, LLAMA_OPTIONS),
            Asset("b", "llama", alternate, {TEXT: "completion"}, LLAMA_OPTIONS),
            Asset("vector", "llama", model, {VECTOR: "embedding"}, {**LLAMA_OPTIONS, "embedding": True}),
        ])
        self.assertTrue(engine.devices("a").devices)
        request = Request("a", TEXT.action, "Once upon a time", {"max_tokens": 4, "temperature": 0.0})
        progress = []
        result = engine.execute(TEXT.processor, request, progress=progress.append)
        self.assertEqual(result["usage"]["completion_tokens"], 4)
        self.assertEqual(progress[0].unit, "sampling_checkpoints")
        self.assertEqual(progress[-1].unit, "tokens")
        self.assertEqual(progress[-1].completed, 4)
        other = engine.execute(
            TEXT.processor, Request("b", TEXT.action, request.inputs, {"max_tokens": 2, "temperature": 0.0})
        )
        self.assertEqual(Path(other["model"]), alternate)
        self.assertEqual(other["usage"]["completion_tokens"], 2)
        vector = engine.execute(VECTOR.processor, Request("vector", VECTOR.action, "An input"))
        self.assertTrue(vector["data"][0]["embedding"])

        chunks = []
        engine.execute(TEXT.processor, request, result_mode=ResultMode.STREAM, emit=chunks.append)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        with engine.open_session("a") as session:
            engine.execute(TEXT.processor, request, session=session)
            chunks.clear()
            engine.execute(
                TEXT.processor, request, session=session, result_mode=ResultMode.STREAM, emit=chunks.append
            )
            self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
            stop = Event()
            chunks.clear()

            def first_chunk(chunk):
                chunks.append(chunk)
                stop.set()

            with self.assertRaises(Cancelled):
                engine.execute(
                    TEXT.processor, request, session=session, result_mode=ResultMode.STREAM,
                    emit=first_chunk, cancellation=stop,
                )
            self.assertEqual(len(chunks), 1)
            self.assertIsNone(chunks[0]["choices"][0]["finish_reason"])
            stop.clear()
            with self.assertRaises(Cancelled):
                engine.execute(
                    TEXT.processor, request, session=session, progress=lambda _item: stop.set(),
                    cancellation=stop,
                )
            engine.execute(TEXT.processor, request, session=session)

    def test_whisper_c4_progress_segment_delivery_and_native_abort(self):
        with TemporaryDirectory(dir=ROOT) as folder:
            speech_path = Path(folder) / "C4 speech sample.wav"
            shutil.copyfile(ROOT / "speech.wav", speech_path)
            engine = Engine({"whisper": WhisperBackend()}, [
                Asset("speech", "whisper", ROOT / "ggml-tiny.en.bin", {AUDIO: "transcribe"})
            ])
            file_object = {
                "owner": "fixture", "virtual_path": "audio.wav", "access_path": os.path.relpath(speech_path),
                "size": speech_path.stat().st_size, "file_type": "audio/wav", "created_at": 0, "updated_at": 0,
            }
            request = Request("speech", AUDIO.action, file_object, {"n_threads": 2, "language": "en"})
            chunks, progress = [], []
            with engine.open_session("speech") as session:
                result = engine.execute(
                    AUDIO.processor, request, session=session, result_mode=ResultMode.STREAM,
                    emit=chunks.append, progress=progress.append,
                )
                self.assertGreater(len(chunks), 0)
                self.assertEqual(result["segments"], len(chunks))
                self.assertTrue(all(chunk.t0 <= chunk.t1 for chunk in chunks))
                self.assertGreater(progress[-1].completed, progress[0].completed)
                stop = Event()
                chunks.clear()
                with self.assertRaises(Cancelled):
                    engine.execute(
                        AUDIO.processor, request, session=session, result_mode=ResultMode.STREAM,
                        emit=chunks.append, progress=lambda _item: stop.set(), cancellation=stop,
                    )
                self.assertEqual(chunks, [])
                self.assertTrue(engine.execute(AUDIO.processor, request, session=session))

    def test_iree_native_arguments_external_parameters_and_release(self):
        mlir = """
          util.global private @scale = #flow.parameter.named<"model"::"scale"> : tensor<2xf32>
          func.func @depth_values(%input: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
            %parameter = util.global.load @scale : tensor<2xf32>
            return %input, %parameter : tensor<2xf32>, tensor<2xf32>
          }
        """
        with TemporaryDirectory(dir=ROOT) as folder:
            module = Path(folder) / "fixture.vmfb"
            module.write_bytes(compile_str(mlir, target_backends=["llvm-cpu"]))
            weights = Path(folder) / "weights.irpa"
            index = runtime.ParameterIndex()
            index.add_buffer("scale", np.array([5.0, 8.0], dtype=np.float32))
            index.create_archive_file(str(weights))
            engine = Engine({"iree": IreeBackend(), "llama": LlamaBackend()}, [
                Asset("vm", "iree", module, {INFER: "depth_values"}, {"parameters": {"model": weights}}),
                Asset("gguf", "llama", ROOT / "stories260K.gguf", {INFER: "completion"}, LLAMA_OPTIONS),
            ])
            request = Request("vm", INFER.action, (np.array([1.0, 2.0], dtype=np.float32),))
            self.assertIn("local-task", {device.identifier for device in engine.devices("vm").devices})
            with engine.open_session("vm") as session:
                with self.assertRaises(Unsupported):
                    engine.execute(
                        INFER.processor, request, session=session, result_mode=ResultMode.STREAM, emit=print
                    )
                output, parameter = engine.execute(INFER.processor, request, session=session)
                self.assertIsInstance(output, runtime.DeviceArray)
                np.testing.assert_array_equal(parameter.to_host(), [5.0, 8.0])
                with self.assertRaises(PermissionError):
                    module.unlink()
            module.unlink()
            weights.unlink()
            completion = engine.execute(
                INFER.processor, Request("gguf", INFER.action, "Once upon", {
                    "max_tokens": 2, "temperature": 0.0,
                })
            )
            self.assertEqual(completion["usage"]["completion_tokens"], 2)

    @unittest.skipUnless(os.environ.get("NATIVE_ENGINE_TEST_CUDA"), "Requires two CUDA devices")
    def test_iree_asset_device_selection(self):
        mlir = """
          func.func @probe(%a: tensor<128xf32>, %b: tensor<128xf32>) -> tensor<128xf32> {
            %result = arith.addf %a, %b : tensor<128xf32>
            return %result : tensor<128xf32>
          }
        """
        backend = IreeBackend()
        devices = [device for device in backend.devices().devices if device.driver == "cuda"]
        self.assertGreaterEqual(len(devices), 2)
        with TemporaryDirectory(dir=ROOT) as folder:
            module = Path(folder) / "cuda.vmfb"
            module.write_bytes(compile_str(
                mlir, target_backends=["cuda"], extra_args=["--iree-cuda-target=sm_89"]
            ))
            engine = Engine({"iree": backend}, [
                Asset(device.identifier, "iree", module, {INFER: "probe"}, {"device": device.identifier})
                for device in devices
            ])
            args = (np.ones(128, dtype=np.float32), np.ones(128, dtype=np.float32))
            for device in devices:
                with self.subTest(device=device.identifier):
                    result = engine.execute(INFER.processor, Request(device.identifier, INFER.action, args))
                    self.assertEqual(result.to_host().shape, (128,))
