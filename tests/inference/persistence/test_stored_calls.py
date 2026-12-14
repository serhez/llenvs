"""A run of a call store read without owning it: a call's request, state and
outcome by its key, read once, as a replay in that run would give them, with
nothing written and nothing sent."""

import pickle
from dataclasses import replace

import pytest

from llenvs.inference.persistence import (
    CallStore,
    CheckpointCorruptionError,
    PersistentBackend,
    StoredCalls,
)
from llenvs.inference.protocol import (
    BackendCapabilities,
    ChatMessage,
    GenerationResult,
    MalformedResponseError,
    PartialBatchError,
    SamplingParams,
)


class Backend:
    """Answers each request with its text; with ``malformed``, every receipt
    fails to parse, a failure the store keeps for good."""

    capabilities = BackendCapabilities(supports_request_progress=True)
    malformed = False

    def __init__(self):
        self.calls = 0

    def descriptor(self):
        return {"identity": {"model": "offline-fixture"}, "provenance": {}}

    def generate_chat_batch(self, batch, params, *, observer=None):
        results = []
        for index, messages in enumerate(batch):
            observer.started(index, 0)
            self.calls += 1
            receipt = {"text": "answer to " + messages[0].content, "draw": self.calls}
            observer.received(index, receipt)
            result = self.reparse_receipt(receipt, params)
            observer.completed(index, result)
            results.append(result)
        return results

    def reparse_receipt(self, receipt, params):
        if self.malformed:
            raise MalformedResponseError("synthetic", provider_error={"code": 400})
        return GenerationResult(text=receipt["text"], metadata={"draw": receipt["draw"]})


def messages(text):
    return [ChatMessage("user", text)]


DESCRIPTOR = {"experiment": "stored-calls"}


def ask(wrapped, text):
    """The outcome of one request: its result, or the error it failed with."""
    try:
        return wrapped.generate_chat(messages(text), SamplingParams(), repeat_id="r")
    except PartialBatchError as error:
        return error.failures[0]


def answered(root, text="question", *, malformed=False):
    """A run with one call made, closed; its fingerprint, the call's key and
    what a replay in the run gives."""
    backend = Backend()
    backend.malformed = malformed
    with CallStore.open(root, run_descriptor=DESCRIPTOR) as store:
        wrapped = PersistentBackend(backend, store)
        ask(wrapped, text)
        replay = ask(wrapped, text)
    assert backend.calls == 1
    return store.fingerprint, replay.metadata["persistence"]["call_key"], replay


def files(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_a_completed_call_reads_as_its_replay_in_its_own_run(tmp_path):
    fingerprint, key, replay = answered(tmp_path)
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        found = stored.call(key)
    assert (found.state, found.result, found.error) == ("completed", replay, None)
    assert found.result.metadata["persistence"] == {
        "run_fingerprint": fingerprint,
        "call_key": key,
        "source": "store",
        "previous_attempts": 0,
    }


def test_reading_writes_nothing_and_sends_nothing(tmp_path):
    fingerprint, key, _ = answered(tmp_path)
    before = files(tmp_path)
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        stored.call(key)
    assert files(tmp_path) == before


def test_a_run_is_read_while_another_process_owns_it(tmp_path):
    fingerprint, key, replay = answered(tmp_path)
    with CallStore.open(tmp_path, run_descriptor=DESCRIPTOR):
        with StoredCalls.open(tmp_path, fingerprint) as stored:
            assert stored.call(key).result == replay


def test_the_request_is_the_one_recorded(tmp_path):
    fingerprint, key, _ = answered(tmp_path, "which column")
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        request = stored.call(key).request
    assert request["arguments"]["input"] == messages("which column")
    assert request["repeat"] == {"explicit": "r"}


def test_a_failed_call_gives_its_restored_error_with_provenance(tmp_path):
    fingerprint, key, replay = answered(tmp_path, malformed=True)
    assert isinstance(replay, MalformedResponseError)
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        found = stored.call(key)
    assert (found.state, found.result) == ("failed", None)
    assert isinstance(found.error, MalformedResponseError)
    assert found.error.metadata["persistence"] == replay.metadata["persistence"]


def record_path(root, fingerprint, key):
    return root / fingerprint / "calls" / key[:2] / f"{key}.pkl"


def stored_record(path):
    return pickle.loads(pickle.loads(path.read_bytes())["payload"])


@pytest.mark.parametrize("state", ["started", "pending", "received"])
def test_a_call_without_an_outcome_gives_its_state_and_none(tmp_path, state):
    """So that a caller never takes an unknown outcome, or a receipt that only
    the run's owner parses, as an answer."""
    fingerprint, key, _ = answered(tmp_path)
    path = record_path(tmp_path, fingerprint, key)
    record = {k: v for k, v in stored_record(path).items() if k != "result"}
    rewrite(path, record | {"state": state})
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        found = stored.call(key)
    assert (found.state, found.result, found.error) == (state, None, None)


def rewrite(path, record):
    import hashlib

    payload = pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
    path.write_bytes(
        pickle.dumps(
            {"payload_sha256": hashlib.sha256(payload).hexdigest(), "payload": payload},
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    )


def test_a_key_the_run_lacks_is_a_key_error(tmp_path):
    fingerprint, key, _ = answered(tmp_path)
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        with pytest.raises(KeyError):
            stored.call("0" * 64)


def test_a_run_that_does_not_exist_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        StoredCalls.open(tmp_path, "0" * 64)
    assert not (tmp_path / ("0" * 64)).exists()


class Reader:
    """A run's reader that records what it is asked for, and raises ``fails``
    for every object, as a GCS reader raises ``ValueError`` for a malformed
    header or a failed checksum."""

    location = "fixture"

    def __init__(self, fails=None):
        self.read_names, self.fails = [], fails

    def read(self, name):
        self.read_names.append(name)
        if self.fails is not None:
            raise self.fails
        return None


class Journal:
    def __init__(self):
        self.readers = []

    def acquire(self, fingerprint):
        raise AssertionError("a reader never acquires a run")

    def reader(self, fingerprint):
        self.readers.append(fingerprint)
        return Reader()


@pytest.mark.parametrize(
    "identifier", ["../" + "0" * 61, "0" * 63, "A" * 64, "0" * 64 + "/x", "", None]
)
def test_an_identifier_that_is_not_a_digest_never_reaches_storage(identifier):
    """So that a fingerprint or key never selects a path outside its run."""
    journal = Journal()
    with pytest.raises(ValueError):
        StoredCalls.open(journal, identifier)
    assert journal.readers == []
    reader = Reader()
    with pytest.raises(ValueError):
        StoredCalls("0" * 64, reader).call(identifier)
    assert reader.read_names == []


@pytest.mark.parametrize(
    "fails", [ValueError("GCS object checksum mismatch"), ValueError("GCS object header malformed")]
)
def test_a_malformed_object_is_corruption_not_absence(fails):
    with pytest.raises(CheckpointCorruptionError):
        StoredCalls("0" * 64, Reader(fails)).call("1" * 64)


@pytest.mark.parametrize(
    ("malformed", "field"),
    [(False, "attempts"), (True, "error")],
    ids=["no attempts", "failed without its error"],
)
def test_a_record_missing_a_field_is_corruption_not_absence(tmp_path, malformed, field):
    fingerprint, key, _ = answered(tmp_path, malformed=malformed)
    path = record_path(tmp_path, fingerprint, key)
    rewrite(path, {k: v for k, v in stored_record(path).items() if k != field})
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        with pytest.raises(CheckpointCorruptionError):
            stored.call(key)


def test_a_corrupted_record_is_refused(tmp_path):
    fingerprint, key, _ = answered(tmp_path)
    path = record_path(tmp_path, fingerprint, key)
    path.write_bytes(path.read_bytes()[:-5] + b"xxxxx")
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        with pytest.raises(CheckpointCorruptionError):
            stored.call(key)


def test_a_record_of_another_request_is_refused(tmp_path):
    fingerprint, key, _ = answered(tmp_path)
    path = record_path(tmp_path, fingerprint, key)
    record = stored_record(path)
    request = record["request"]
    changed = {**request, "arguments": {**request["arguments"], "input": messages("other")}}
    rewrite(path, record | {"request": changed})
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        with pytest.raises(CheckpointCorruptionError):
            stored.call(key)


def test_the_result_given_is_a_copy(tmp_path):
    fingerprint, key, _ = answered(tmp_path)
    with StoredCalls.open(tmp_path, fingerprint) as stored:
        first = stored.call(key)
        first.result.metadata["draw"] = "changed"
        first.request["repeat"] = "changed"
        again = stored.call(key)
    assert again.result.metadata["draw"] == 1
    assert again.request["repeat"] == {"explicit": "r"}
    assert replace(first.result, metadata={}) == replace(again.result, metadata={})


def test_a_gcs_run_is_read_without_taking_ownership(gcs_root, gcs_stores, cloud):
    store = gcs_stores(descriptor=DESCRIPTOR)
    backend = Backend()
    wrapped = PersistentBackend(backend, store)
    first = wrapped.generate_chat(messages("question"), SamplingParams(), repeat_id="r")
    fingerprint, key = store.fingerprint, first.metadata["persistence"]["call_key"]
    replay = wrapped.generate_chat(messages("question"), SamplingParams(), repeat_id="r")
    objects = dict(cloud.objects)
    cloud.operations.clear()
    with StoredCalls.open(gcs_root(), fingerprint) as stored:
        found = stored.call(key)
    assert found.result == replay
    assert found.request["arguments"]["input"] == messages("question")
    assert cloud.objects == objects
    assert {operation for operation, _ in cloud.operations} <= {"get", "list"}
    assert backend.calls == 1
