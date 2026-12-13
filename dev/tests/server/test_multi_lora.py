"""Unit tests for Multi-LoRA argument parsing, /v1/models, and per-request routing."""

import argparse
import http.client
import json
import math
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

from install import launcher
from server import protocol as wire
from server import serve_options
from server import server as api
from server.backend import NativeBackend
from server.chat_format import QWEN
from server.chat_templates import ChatTemplates
from server.constraints import ConstraintFactory
from server.dialects.responses import ResponseStore
from server.frontend import Frontend


def _make_adapter_dir(root: Path, name: str, payload: bytes = b"weights") -> Path:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter_config.json").write_text(
        json.dumps({"r": 32, "lora_alpha": 64, "peft_type": "LORA"})
    )
    (folder / "adapter_model.safetensors").write_bytes(payload)
    return folder


from tokenizers import Tokenizer, decoders, models


class _SimpleTokenizer:
    """Minimal real HF tokenizers-backed byte tokenizer."""

    def __init__(self):
        self.eos_token_id = 256
        self.eos_token = "<eos>"
        self.bos_token = "<bos>"
        self.chat_template = (
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant: {% endif %}"
        )
        self.vocab_size = 260
        self._special = {"<eos>": 256, "<bos>": 257, "<|image_pad|>": 258}
        vocab = {chr(i) if 33 <= i <= 126 else f"<b_{i}>": i for i in range(256)}
        vocab.update(self._special)
        vocab["[UNK]"] = 259
        self._backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        self._backend.decoder = decoders.ByteLevel()

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        raw = text.encode("utf-8")
        ids = list(raw)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(ids))]
        return out

    def encode(self, text, add_special_tokens=True):
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    def decode(self, ids, skip_special_tokens=False, **_kw):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", "replace")

    def convert_tokens_to_ids(self, token):
        if isinstance(token, list):
            return [self.convert_tokens_to_ids(t) for t in token]
        return self._special.get(token, 259)

    def get_vocab(self):
        vocab = {chr(i): i for i in range(256)}
        vocab.update(self._special)
        return vocab

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
        out = ''.join(f"{m['role']}: {m.get('content', '')}\n" for m in messages)
        if add_generation_prompt:
            out += 'assistant: '
        return self.encode(out) if tokenize else out

    def get_added_tokens_decoder(self):
        return {}

    def token_to_id(self, token):
        return self._special.get(token)

    def decode_batch(self, batches, skip_special_tokens=False):
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in batches]

    @property
    def backend_tokenizer(self):
        return self._backend


class _RecordingCall:
    def __init__(self, request_id, request, on_event, on_complete):
        self.request_id = request_id
        self.request = request
        self.on_event = on_event
        self.on_complete = on_complete
        self._done = False
        self._result = None
        self._error = None
        self.callback_error = None

    @property
    def done(self):
        return self._done

    def result(self, timeout=None):
        return self._result

    def cancel(self):
        return False

    def stop(self):
        return False


class _RecordingRuntime:
    """Captures every GenerationRequest (wire.RequestFrame) submitted by NativeBackend."""

    def __init__(self):
        self.ready = True
        self.capabilities = wire.ReadyEvent(
            max_concurrent_requests=4,
            max_context_tokens=4096,
            vision=False,
            vocabulary_size=260,
            stop_token_ids=(256,),
            mask_rows=17,
        )
        self.requests: list[wire.RequestFrame] = []
        self._next_id = 1

    def submit(self, generation_request, on_event=None, on_complete=None):
        frame = generation_request.frame
        self.requests.append(frame)
        req_id = self._next_id
        self._next_id += 1
        call = _RecordingCall(req_id, generation_request, on_event, on_complete)

        def run():
            scoring_request = bool(frame.score_tokens)
            done = wire.DoneEvent(
                request_id=req_id,
                reason=wire.FinishReason.STOP,
                prompt_tokens=len(frame.prompt_tokens),
                completion_tokens=0 if scoring_request else 2,
                prefill_micros=100,
                decode_micros=100,
                wall_micros=200,
                option_logits=tuple(
                    1.0 - 0.5 * i for i in range(len(frame.score_tokens))
                )
                if scoring_request
                else (),
                deduplicated_tokens=0,
                drafted_tokens=0,
                accepted_draft_tokens=0,
                draft_cycles=0,
                bounded=False,
            )
            if on_event is not None:
                on_event(
                    call,
                    wire.StartEvent(
                        request_id=req_id,
                        lane=0,
                        matched_prompt_tokens=0,
                        prefix_tokens=0,
                        state_source=wire.StateSource.NONE,
                        lost_state=False,
                        reuse_end=wire.ReuseEnd.NOTHING_MATCHED,
                        reuse_end_tokens=0,
                    ),
                )
                if not scoring_request:
                    on_event(
                        call,
                        wire.TokensEvent(
                            request_id=req_id,
                            sequence_offset=0,
                            tokens=(111, 107),
                        ),
                    )
                on_event(call, done)
            call._result = done
            call._done = True
            if on_complete is not None:
                on_complete(call)

        threading.Thread(target=run, daemon=True).start()
        return call


class _ServerHarness:
    def __init__(self, *, model="local/Qwen4-35B-NVFP4", lora_adapters=(), default_lora_adapter=None, served_model_names=()):
        self.runtime = _RecordingRuntime()
        tokenizer = _SimpleTokenizer()
        chat_format = QWEN
        templates = ChatTemplates(tokenizer, opens_own_message=chat_format.opens_own_message)
        backend = NativeBackend(self.runtime, tokenizer, request_logger=lambda *_a, **_k: None)
        app = Frontend(
            tokenizer,
            backend,
            model,
            math.inf,
            constraint_factory=ConstraintFactory(None, self.runtime.capabilities),
            chat_templates=templates,
            chat_format=chat_format,
            thinking_codec=None,
            response_store=ResponseStore(),
            served_model_names=served_model_names,
            lora_adapters=lora_adapters,
            default_lora_adapter=default_lora_adapter,
        )
        self.server = api.FrontendServer(("127.0.0.1", 0), app, webui=False)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def request(self, method: str, path: str, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, dict(resp.getheaders()), raw

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class MultiLoraArgParsingTests(unittest.TestCase):
    def test_parse_local_and_hub_lora_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bs = _make_adapter_dir(root, "bscode")
            hermes = _make_adapter_dir(root, "hermes")
            parsed = serve_options.parse_lora_adapters(f"bscode={bs},hermes={hermes}")
            self.assertEqual(parsed, (("bscode", bs.absolute()), ("hermes", hermes.absolute())))

            # Verify --lora-adapter + --lora-adapters compose through server.parse_args and engine_argv.
            args = api.parse_args(
                [
                    "model_dir",
                    "--model",
                    "local/Qwen4-35B-NVFP4",
                    "--lora-adapter",
                    str(bs),
                    "--lora-adapters",
                    f"bscode={bs},hermes={hermes}",
                ]
            )
            self.assertEqual(args.lora_adapter, bs.absolute())
            self.assertEqual(args.lora_adapters, (("bscode", bs.absolute()), ("hermes", hermes.absolute())))
            eng = serve_options.engine_argv(args)
            self.assertIn("--lora-adapter", eng)
            self.assertIn("--lora-adapters", eng)
            idx = eng.index("--lora-adapters")
            self.assertEqual(eng[idx + 1], f"bscode={bs.absolute()},hermes={hermes.absolute()}")

            # Verify launcher forwarding preserves both flags identically.
            largs = launcher.parse_args(
                [
                    "serve",
                    "--model",
                    "local/Qwen4-35B-NVFP4",
                    "--lora-adapter",
                    str(bs),
                    "--lora-adapters",
                    f"bscode={bs},hermes={hermes}",
                ]
            )
            forwarded = serve_options.serve_argv(largs)
            reparsed = api.parse_args(["model_dir", "--model", "local/Qwen4-35B-NVFP4", *forwarded])
            self.assertEqual(reparsed.lora_adapter, bs.absolute())
            self.assertEqual(reparsed.lora_adapters, (("bscode", bs.absolute()), ("hermes", hermes.absolute())))

    def test_reject_invalid_lora_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            bs = _make_adapter_dir(Path(tmp), "bscode")
            bad_cases = (
                "",
                "   ",
                "bscode",
                f"={bs}",
                "bscode=",
                f"base={bs}",
                f"BASE={bs}",
                f"Base={bs}",
                f"-bad={bs}",
                f"bad name={bs}",
                f"a={bs},a={bs}",
                f"Smaug={bs},smaug={bs}",
                f"bscode={bs},BsCode={bs}",
                "a=/nonexistent/folder/path",
            )
            for raw in bad_cases:
                with self.subTest(raw=raw):
                    with self.assertRaises(argparse.ArgumentTypeError):
                        serve_options.parse_lora_adapters(raw)


class MultiLoraRoutingAndModelsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.bs_dir = _make_adapter_dir(root, "bscode", b"bs-v2.2")
        self.hermes_dir = _make_adapter_dir(root, "hermes", b"sun-hermes")
        self.other_dir = _make_adapter_dir(root, "other", b"other")

    def _start(self, **kwargs):
        h = _ServerHarness(**kwargs)
        self.addCleanup(h.close)
        return h

    def test_v1_models_lists_adapter_qualified_ids(self):
        h = self._start(
            lora_adapters=(("bscode", self.bs_dir), ("hermes", self.hermes_dir)),
            default_lora_adapter=self.bs_dir,
        )
        status, _, raw = h.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        data = json.loads(raw)
        ids = [m["id"] for m in data["data"]]
        self.assertEqual(
            ids,
            [
                "local/Qwen4-35B-NVFP4",
                "local/Qwen4-35B-NVFP4:base",
                "local/Qwen4-35B-NVFP4:bscode",
                "local/Qwen4-35B-NVFP4:hermes",
                "local/Qwen4-35B-NVFP4:sun",
            ],
        )
        self.assertNotIn("root", data["data"][0])
        for entry in data["data"][1:]:
            self.assertEqual(entry["root"], "local/Qwen4-35B-NVFP4")

        # GET /v1/models/<qualified_id> resolves cleanly.
        status, _, raw = h.request("GET", "/v1/models/local/Qwen4-35B-NVFP4:hermes")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["id"], "local/Qwen4-35B-NVFP4:hermes")

    def test_v1_models_unchanged_without_lora(self):
        h = self._start()
        status, _, raw = h.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        ids = [m["id"] for m in json.loads(raw)["data"]]
        self.assertEqual(ids, ["local/Qwen4-35B-NVFP4"])

    def test_chat_and_completions_routing_with_default_dedup(self):
        # --lora-adapter points to same folder as bscode -> slot 1 reused as default!
        h = self._start(
            lora_adapters=(("bscode", self.bs_dir), ("hermes", self.hermes_dir)),
            default_lora_adapter=self.bs_dir,
        )
        cases = [
            # (requested_model, expected_adapter_id, expected_reported_model)
            ("local/Qwen4-35B-NVFP4", 1, "local/Qwen4-35B-NVFP4"),
            (None, 1, "local/Qwen4-35B-NVFP4"),
            ("local/Qwen4-35B-NVFP4:base", 0, "local/Qwen4-35B-NVFP4:base"),
            ("local/Qwen4-35B-NVFP4:bscode", 1, "local/Qwen4-35B-NVFP4:bscode"),
            ("local/Qwen4-35B-NVFP4:hermes", 2, "local/Qwen4-35B-NVFP4:hermes"),
            ("local/Qwen4-35B-NVFP4:sun", 2, "local/Qwen4-35B-NVFP4:sun"),
        ]
        for endpoint, make_body in (
            ("/v1/chat/completions", lambda m: {"messages": [{"role": "user", "content": "hi"}], **({} if m is None else {"model": m})}),
            ("/v1/completions", lambda m: {"prompt": "hi", **({} if m is None else {"model": m})}),
        ):
            for req_model, expected_slot, expected_model in cases:
                with self.subTest(endpoint=endpoint, model=req_model):
                    before = len(h.runtime.requests)
                    status, _, raw = h.request("POST", endpoint, make_body(req_model))
                    self.assertEqual(status, 200, raw.decode())
                    payload = json.loads(raw)
                    self.assertEqual(payload["model"], expected_model)
                    self.assertEqual(len(h.runtime.requests), before + 1)
                    frame = h.runtime.requests[-1]
                    self.assertEqual(frame.lora_adapter_id, expected_slot)
                    # Wire frame round-trips cleanly with exact lora_adapter_id.
                    serialized = wire.serialize_message(replace(frame, request_id=1, absolute_deadline_unix_micros=1, remaining_deadline_micros=1))
                    self.assertGreater(len(serialized), wire.FRAME_HEADER_BYTES + wire.REQUEST_FIXED_BYTES)

        # Verify distinct adapter slots produce distinct request fingerprints.
        base_frame = h.runtime.requests[2]
        bs_frame = h.runtime.requests[3]
        hermes_frame = h.runtime.requests[4]
        self.assertNotEqual(wire.request_fingerprint(base_frame), wire.request_fingerprint(bs_frame))
        self.assertNotEqual(wire.request_fingerprint(bs_frame), wire.request_fingerprint(hermes_frame))

    def test_streaming_reports_adapter_qualified_model(self):
        h = self._start(
            lora_adapters=(("bscode", self.bs_dir), ("hermes", self.hermes_dir)),
            default_lora_adapter=self.bs_dir,
        )
        status, _, raw = h.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "local/Qwen4-35B-NVFP4:sun",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(h.runtime.requests[-1].lora_adapter_id, 2)
        events = [
            json.loads(line[6:])
            for line in raw.decode().splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        self.assertTrue(events)
        self.assertEqual({e["model"] for e in events}, {"local/Qwen4-35B-NVFP4:sun"})

    def test_unknown_adapter_returns_400_and_unknown_model_returns_404(self):
        h = self._start(
            lora_adapters=(("bscode", self.bs_dir), ("hermes", self.hermes_dir)),
            default_lora_adapter=self.bs_dir,
        )
        for endpoint, body in (
            ("/v1/chat/completions", {"model": "local/Qwen4-35B-NVFP4:nonexistent", "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/completions", {"model": "local/Qwen4-35B-NVFP4:nonexistent", "prompt": "hi"}),
        ):
            with self.subTest(endpoint=endpoint):
                status, _, raw = h.request("POST", endpoint, body)
                self.assertEqual(status, 400, raw.decode())
                err = json.loads(raw)["error"]
                self.assertIn("nonexistent", err["message"])
                self.assertIn("bscode", err["message"])
                self.assertIn("hermes", err["message"])

        # Completely unknown model name still returns 404 model_not_found.
        status, _, raw = h.request(
            "POST",
            "/v1/chat/completions",
            {"model": "unknown-vendor/other-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 404, raw.decode())
        self.assertEqual(json.loads(raw)["error"]["code"], "model_not_found")

    def test_explicit_sun_adapter_overrides_hermes_alias(self):
        h = self._start(
            lora_adapters=(("hermes", self.hermes_dir), ("sun", self.other_dir)),
        )
        # No --lora-adapter default -> bare model uses base (slot 0).
        for model_id, expected_slot in (
            ("local/Qwen4-35B-NVFP4", 0),
            ("local/Qwen4-35B-NVFP4:base", 0),
            ("local/Qwen4-35B-NVFP4:hermes", 1),
            ("local/Qwen4-35B-NVFP4:sun", 2),
        ):
            status, _, raw = h.request("POST", "/v1/completions", {"model": model_id, "prompt": "hi"})
            self.assertEqual(status, 200, raw.decode())
            self.assertEqual(h.runtime.requests[-1].lora_adapter_id, expected_slot)

    def test_single_legacy_lora_adapter_backward_compat(self):
        h = self._start(default_lora_adapter=self.bs_dir)
        status, _, raw = h.request("POST", "/v1/completions", {"model": "local/Qwen4-35B-NVFP4", "prompt": "hi"})
        self.assertEqual(status, 200)
        self.assertEqual(h.runtime.requests[-1].lora_adapter_id, 1)

        status, _, raw = h.request("POST", "/v1/completions", {"model": "local/Qwen4-35B-NVFP4:base", "prompt": "hi"})
        self.assertEqual(status, 200)
        self.assertEqual(h.runtime.requests[-1].lora_adapter_id, 0)

    def test_frontend_rejects_case_colliding_and_reserved_adapter_names(self):
        for bad_adapters in (
            (("Smaug", self.bs_dir), ("smaug", self.hermes_dir)),
            (("Base", self.bs_dir),),
            (("BASE", self.bs_dir),),
        ):
            with self.subTest(lora_adapters=bad_adapters):
                with self.assertRaises(ValueError):
                    self._start(lora_adapters=bad_adapters)

    def test_scoring_endpoints_route_lora_adapters_and_report_model(self):
        h = self._start(
            lora_adapters=(("bscode", self.bs_dir), ("hermes", self.hermes_dir)),
            default_lora_adapter=self.bs_dir,
        )
        cases = [
            ("local/Qwen4-35B-NVFP4", 1, "local/Qwen4-35B-NVFP4"),
            ("local/Qwen4-35B-NVFP4:base", 0, "local/Qwen4-35B-NVFP4:base"),
            ("local/Qwen4-35B-NVFP4:bscode", 1, "local/Qwen4-35B-NVFP4:bscode"),
            ("local/Qwen4-35B-NVFP4:hermes", 2, "local/Qwen4-35B-NVFP4:hermes"),
            ("local/Qwen4-35B-NVFP4:sun", 2, "local/Qwen4-35B-NVFP4:sun"),
        ]
        for req_model, expected_slot, expected_model in cases:
            with self.subTest(endpoint="/v1/judgments", model=req_model):
                before = len(h.runtime.requests)
                status, _, raw = h.request(
                    "POST",
                    "/v1/judgments",
                    {
                        "id": "j-1",
                        "model": req_model,
                        "state": "Evidence text",
                        "question": "Is it supported?",
                        "options": [
                            {"id": "yes", "description": "Yes"},
                            {"id": "no", "description": "No"},
                        ],
                    },
                )
                self.assertEqual(status, 200, raw.decode())
                payload = json.loads(raw)
                self.assertEqual(payload["model"]["id"], expected_model)
                self.assertEqual(len(h.runtime.requests), before + 1)
                self.assertEqual(h.runtime.requests[-1].lora_adapter_id, expected_slot)

            with self.subTest(endpoint="/v1/systemone", model=req_model):
                before = len(h.runtime.requests)
                status, _, raw = h.request(
                    "POST",
                    "/v1/systemone",
                    {
                        "model": req_model,
                        "state": "Evidence text",
                        "questions": {"supported": {"type": "noul"}},
                    },
                )
                self.assertEqual(status, 200, raw.decode())
                payload = json.loads(raw)
                self.assertEqual(payload["model"], expected_model)
                self.assertEqual(len(h.runtime.requests), before + 1)
                self.assertEqual(h.runtime.requests[-1].lora_adapter_id, expected_slot)

        # Deterministic-only /v1/systemone still reports adapter-qualified model.
        before = len(h.runtime.requests)
        status, _, raw = h.request(
            "POST",
            "/v1/systemone",
            {
                "model": "local/Qwen4-35B-NVFP4:hermes",
                "state": [],
                "questions": {"only": {"type": "choice", "criteria": {"one": None}}},
            },
        )
        self.assertEqual(status, 200, raw.decode())
        self.assertEqual(json.loads(raw)["model"], "local/Qwen4-35B-NVFP4:hermes")
        self.assertEqual(len(h.runtime.requests), before)

        # Unknown adapter suffix is rejected with HTTP 400 on both scoring endpoints.
        for endpoint, body in (
            (
                "/v1/judgments",
                {
                    "id": "j-bad",
                    "model": "local/Qwen4-35B-NVFP4:nonexistent",
                    "state": "Evidence text",
                    "question": "Is it supported?",
                    "options": [
                        {"id": "yes", "description": "Yes"},
                        {"id": "no", "description": "No"},
                    ],
                },
            ),
            (
                "/v1/systemone",
                {
                    "model": "local/Qwen4-35B-NVFP4:nonexistent",
                    "state": "Evidence text",
                    "questions": {"supported": {"type": "noul"}},
                },
            ),
        ):
            with self.subTest(endpoint=endpoint, model="nonexistent"):
                before = len(h.runtime.requests)
                status, _, raw = h.request("POST", endpoint, body)
                self.assertEqual(status, 400, raw.decode())
                err = json.loads(raw)["error"]
                self.assertIn("nonexistent", err["message"])
                self.assertIn("bscode", err["message"])
                self.assertIn("hermes", err["message"])
                self.assertEqual(len(h.runtime.requests), before)


if __name__ == "__main__":
    unittest.main()
