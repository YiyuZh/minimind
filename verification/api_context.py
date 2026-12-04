"""Exercise the actual FastAPI endpoint, native model, tokenizer and OpenAI Python client on loopback."""

import contextlib
import argparse
import hashlib
import importlib.util
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="-1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)
if os.name == "nt":
    import datasets  # Load PyArrow before Torch on Windows.
import httpx
import openai
import psutil
import torch
import uvicorn
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("label", choices=("upstream", "candidate"))
parser.add_argument("server", type=Path)
parser.add_argument("repo", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--documents", type=Path)
parser.add_argument("--weights", type=Path)
args = parser.parse_args()
TREE = args.repo.resolve()
sys.path.insert(0, str(TREE))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

question = "MiniMind 的预训练使用什么数据集？"


def ask(source):
    return [
        {
            "role": "user",
            "content": "请根据以下项目资料回答问题。\n资料：\n"
            + source
            + "\n问题："
            + question,
        }
    ]


def module(label, path):
    spec = importlib.util.spec_from_file_location("serving_" + label, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@contextlib.contextmanager
def serving(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    cfg = uvicorn.Config(
        app=app, host="127.0.0.1", port=port, log_level="error", access_log=False
    )
    server = uvicorn.Server(cfg)
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    thread.start()
    try:
        for _ in range(250):
            if server.started:
                break
            if not thread.is_alive():
                raise RuntimeError("test server stopped")
            time.sleep(0.02)
        assert server.started
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
        assert not thread.is_alive()


def digest(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()


def inspect_http(resp):
    record = {
        "http": resp.status_code,
        "type": resp.headers.get("content-type", "").split(";")[0],
    }
    if record["type"] == "text/event-stream":
        chunks = [
            json.loads(s[6:])
            for s in resp.text.splitlines()
            if s.startswith("data: ") and s[6:] != "[DONE]"
        ]
        record["errors"] = [s["error"] for s in chunks if "error" in s]
        record["finishes"] = [
            ch["finish_reason"]
            for s in chunks
            for ch in s.get("choices", [])
            if ch.get("finish_reason")
        ]
        record["content"] = "".join(
            ch["delta"].get("content", "")
            for s in chunks
            for ch in s.get("choices", [])
        )
        record["tools"] = [
            v["function"]
            for s in chunks
            for ch in s.get("choices", [])
            for v in ch["delta"].get("tool_calls", [])
        ]
    else:
        v = resp.json()
        if resp.status_code == 200:
            record["content"] = v["choices"][0]["message"]["content"]
            record["finishes"] = [v["choices"][0]["finish_reason"]]
            record["tools"] = [
                v["function"] for v in v["choices"][0]["message"].get("tool_calls", [])
            ]
        else:
            record["error"] = v.get("error", v.get("detail"))
    return record


def probe(server_path, label, tok, readmes, out):
    api = module(label, server_path)
    api.device = "cpu"
    api.tokenizer = tok
    totals = {"requests": 0, "generations": 0, "forwards": 0}
    calls = []
    scripted = []
    cursor = []

    @api.app.middleware("http")
    async def count_request(request, call_next):
        totals["requests"] += 1
        return await call_next(request)

    def install(model):
        api.model = model.eval()
        original = model.generate

        def generate(*args, **kwargs):
            x = args[0] if args else kwargs["input_ids"]
            entry = {
                "size": x.shape[1],
                "input_sha256": digest(x),
                "max_new": kwargs.get("max_new_tokens"),
            }
            calls.append(entry)
            totals["generations"] += 1
            cursor.clear()
            r = original(*args, **kwargs)
            entry["generated"] = r[0, x.shape[1] :].tolist()
            return r

        def counted(module, inputs):
            totals["forwards"] += 1

        def force(layer, inputs, logits):
            if scripted:
                token = scripted[min(len(cursor), len(scripted) - 1)]
                cursor.append(token)
                logits.fill_(-1e3)
                logits[..., token] = 1e3

        model.generate = generate
        model.model.register_forward_pre_hook(counted)
        model.lm_head.register_forward_hook(force)

    def tiny(limit):
        torch.manual_seed(20261204)
        return MiniMindForCausalLM(
            MiniMindConfig(
                hidden_size=64, num_hidden_layers=1, max_position_embeddings=limit
            )
        )

    normal = [
        {"role": "system", "content": "请根据资料回答。"},
        {"role": "user", "content": "资料记载，1997 年播出了这部电视剧。哪一年播出？"},
    ]

    def render(msg, **kw):
        return tok.apply_chat_template(
            msg,
            tokenize=True,
            add_generation_prompt=True,
            open_thinking=kw.get("open_thinking", False),
            tools=kw.get("tools"),
        )

    N = len(render(normal))
    not_eos = tok("好", add_special_tokens=False).input_ids[0]
    assert not_eos != tok.eos_token_id
    with serving(api.app) as url, httpx.Client(trust_env=False, timeout=90) as client:

        def direct(name, msg, stream=False, max_tokens=2, **kwargs):
            args = {
                "model": "minimind",
                "messages": msg,
                "stream": stream,
                "temperature": 0,
                **kwargs,
            }
            if max_tokens is not None:
                args["max_tokens"] = max_tokens
            before = totals.copy()
            start = len(calls)
            response = client.post(url + "/chat/completions", json=args)
            item = inspect_http(response)
            item["counts"] = {k: totals[k] - n for k, n in before.items()}
            item["calls"] = calls[start:]
            out[name + ("-stream" if stream else "-plain")] = item
            return item

        install(tiny(32768))
        for lang, doc in readmes.items():
            msg = ask(doc)
            assert len(render(msg)) > 32768
            for stream in (False, True):
                direct(lang, msg, stream, max_tokens=1)
        # Small native windows let the same genuine generate() reach the last legal position.
        for name, limit, cap, sequence in [
            ("fits", N + 3, 3, [not_eos]),
            ("last-input-position", N, 1, [not_eos]),
            ("overflow-while-decoding", N + 1, 6, [not_eos]),
            ("excess-cap-early-eos", N + 2, 8, [tok.eos_token_id]),
            ("eos-on-last-position", N + 1, 6, [not_eos, tok.eos_token_id]),
            ("default-near-end", N + 1, None, [not_eos]),
            ("input-one-too-long", N - 1, 1, [not_eos]),
        ]:
            install(tiny(limit))
            scripted[:] = sequence
            for stream in (False, True):
                direct(name, normal, stream, max_tokens=cap)
        tool_ids = tok.encode(
            '<tool_call>{"name":"lookup","arguments":{"year":1997}}</tool_call>',
            add_special_tokens=False,
        )
        for name, slots in (
            ("complete-tool", len(tool_ids) + 1),
            ("cut-tool", len(tool_ids) // 2),
        ):
            install(tiny(N + slots - 1))
            scripted[:] = [*tool_ids, tok.eos_token_id]
            for stream in (False, True):
                direct(name, normal, stream, max_tokens=len(tool_ids) + 4)
        scripted.clear()
        original_limit = tok.model_max_length
        tok.model_max_length = N - 1
        install(tiny(N + 5))
        try:
            for stream in (False, True):
                direct("tokenizer-input-limit", normal, stream, max_tokens=1)
        finally:
            tok.model_max_length = original_limit
        # Use the repository's full README and the native default position window for SDK retries.
        install(tiny(32768))
        sdk_messages = ask(readmes["Chinese-readme"])
        with openai.OpenAI(
            base_url=url, api_key="offline", http_client=httpx.Client(trust_env=False)
        ) as sdk:
            for stream in (False, True):
                before = totals.copy()
                try:
                    v = sdk.chat.completions.create(
                        model="minimind",
                        messages=sdk_messages,
                        max_tokens=1,
                        stream=stream,
                        temperature=0,
                    )
                    if stream:
                        list(v)
                except openai.APIError as exc:
                    record = {
                        "exception": type(exc).__name__,
                        "http": getattr(exc, "status_code", None),
                        "code": getattr(exc, "code", None),
                    }
                else:
                    raise AssertionError("overlong prompt unexpectedly completed")
                record["counts"] = {k: totals[k] - n for k, n in before.items()}
                record["prompt_tokens"] = len(render(sdk_messages))
                out["sdk-overlong-" + ("stream" if stream else "plain")] = record
        scripted.clear()
        if args.weights:
            with args.weights.open("rb") as weight_file:
                assert (
                    hashlib.file_digest(weight_file, "sha256").hexdigest()
                    == "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"
                )
            official = MiniMindForCausalLM(
                MiniMindConfig(hidden_size=768, num_hidden_layers=8)
            )
            official.load_state_dict(
                torch.load(args.weights, map_location="cpu", weights_only=True),
                strict=True,
            )
            install(official)
            for stream in (False, True):
                direct(
                    "released-README",
                    ask(readmes["Chinese-readme"]),
                    stream,
                    max_tokens=1,
                )
                direct("released-SFT", normal, stream, max_tokens=6)
                direct(
                    "released-tools",
                    normal,
                    stream,
                    max_tokens=2,
                    tools=[
                        {
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "description": "在资料中查找年份",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    open_thinking=True,
                )
        tiny_qwen = Qwen3ForCausalLM(
            Qwen3Config(
                hidden_size=48,
                intermediate_size=96,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=12,
                vocab_size=len(tok),
                max_position_embeddings=128,
                bos_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        )
        install(tiny_qwen)
        scripted[:] = [not_eos]
        for stream in (False, True):
            direct("HF-Qwen3", normal, stream, max_tokens=2)
    return N


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    tok = AutoTokenizer.from_pretrained(TREE / "model", local_files_only=True)
    doc_dir = args.documents or TREE
    docs = {
        k: (doc_dir / f).read_text(encoding="utf-8-sig")
        for k, f in (
            ("Chinese-readme", "README.md"),
            ("English-readme", "README_en.md"),
        )
    }
    label, src = args.label, args.server
    data = {}
    n = probe(Path(src), label, tok, docs, data)
    receipt = {
        "mode": label,
        "torch": torch.__version__,
        "openai": openai.__version__,
        "short_prompt_tokens": n,
        "runs": data,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / (label + ".json")
    dest.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for k in (
        "Chinese-readme-plain",
        "Chinese-readme-stream",
        "overflow-while-decoding-plain",
        "sdk-overlong-plain",
        "released-SFT-plain",
    ):
        if k not in data:
            continue
        v = data[k]
        print(
            k,
            {t: v[t] for t in ("http", "finishes", "exception", "counts") if t in v},
            flush=True,
        )


if __name__ == "__main__":
    main()
