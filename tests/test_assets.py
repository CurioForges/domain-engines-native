import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from native_engines import Asset, Cancelled, Engine, Operation, Processor, Request, ResultMode, Unsupported
from native_engines.backends.contract import Capability, Description, NativeParameter, Resources, Unit


OP = Operation(Processor.INFERENCE, "infer")


class ObservedBackend:
    """Controllable native-call boundary for resource ownership assertions."""

    def __init__(self):
        self.loads = []
        self.releases = []

    def describe(self, asset):
        return Description(
            {"native": Unit(
                "input", "output", Capability.NATIVE_FUNCTION, {"knob": NativeParameter("object")},
                frozenset(ResultMode),
            )},
            {}, Resources("fixture", frozenset(), "Recording release"),
        )

    def load(self, asset, control):
        loaded = ObservedResource(self.releases)
        self.loads.append(loaded)
        return loaded


class ObservedResource:
    def __init__(self, releases):
        self.releases = releases

    def execute(self, unit, inputs, params, control):
        if control.emit is not None:
            control.publish(inputs)
            control.publish(params)
            return "complete"
        return inputs, params

    def close(self):
        self.releases.append(self)


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.backend = ObservedBackend()
        self.engine = Engine({"observed": self.backend}, [
            Asset("model", "observed", Path("unopened"), {OP: "native"}),
            Asset("alternative", "observed", Path("unopened"), {OP: "native"}),
        ])
        self.input = object()
        self.request = Request("model", "infer", self.input, {"knob": 12})

    def test_four_modes_and_resource_lifetimes(self):
        self.assertEqual(self.engine.execute(OP.processor, self.request), (self.input, {"knob": 12}))
        chunks = []
        self.assertEqual(self.engine.execute(
            OP.processor, self.request, result_mode=ResultMode.STREAM, emit=chunks.append
        ), "complete")
        self.assertEqual(chunks, [self.input, {"knob": 12}])
        self.assertEqual(self.backend.loads, self.backend.releases)

        with self.engine.open_session("model") as session:
            self.engine.execute(OP.processor, self.request, session=session)
            chunks.clear()
            self.engine.execute(
                OP.processor, self.request, session=session, result_mode=ResultMode.STREAM, emit=chunks.append
            )
            self.assertEqual(chunks, [self.input, {"knob": 12}])
            self.assertEqual(len(self.backend.loads), 3)
            self.assertEqual(len(self.backend.releases), 2)
            with self.assertRaises(Unsupported):
                self.engine.execute(OP.processor, Request("alternative", "infer", None), session=session)
        self.assertEqual(self.backend.loads, self.backend.releases)

    def test_invalidation_during_delivery_stops_and_defers_release(self):
        entered, resume = Event(), Event()
        session = self.engine.open_session("model")
        chunks = []

        def blocked_consumer(item):
            chunks.append(item)
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("Test did not resume the consumer")

        with ThreadPoolExecutor(max_workers=1) as pool:
            active = pool.submit(
                self.engine.execute, OP.processor, self.request, session=session,
                result_mode=ResultMode.STREAM, emit=blocked_consumer,
            )
            try:
                self.assertTrue(entered.wait(5))
                session.close()
                self.assertEqual(self.backend.releases, [])
            finally:
                resume.set()
            with self.assertRaises(Cancelled):
                active.result(timeout=5)
        self.assertEqual(chunks, [self.input])
        session.close()
        self.assertEqual(self.backend.loads, self.backend.releases)
        with self.assertRaises(Cancelled):
            self.engine.execute(OP.processor, self.request, session=session)

    def test_unsupported_requests_fail_before_loading(self):
        with self.assertRaises(Unsupported):
            self.engine.execute(Processor.VIDEO, self.request)
        with self.assertRaises(Unsupported):
            self.engine.execute(OP.processor, Request("model", "infer", None, {"unknown": 1}))
        self.assertEqual(self.backend.loads, [])

    def test_consumer_failure_releases_message_resource(self):
        def reject(_item):
            raise ConnectionError("Consumer disconnected")

        with self.assertRaises(ConnectionError):
            self.engine.execute(OP.processor, self.request, result_mode=ResultMode.STREAM, emit=reject)
        self.assertEqual(self.backend.loads, self.backend.releases)
