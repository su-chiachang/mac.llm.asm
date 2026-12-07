#!/usr/bin/env python3
"""llm-asm as an asm-llm-server engine (Engine ABI v1, M5.6; engine/serve.S).

ABI level (llm-asm --model ID -m MODEL as a child, frames on its pipes), for
the CPU and for --gpu:
  1. single turn: the qwen3-rendered prompt (as the server's --template qwen3
     renders it) gives READY with the CLI's prompt token count and, greedy,
     exactly the CLI's `-p` output (so _tok_encode_special == _tok_chat_prompt);
  2. multi-turn prefix reuse: turn 2 (turn 1 + its answer + a new question)
     reports the whole previous KV as cached and answers exactly as a fresh
     engine with no cache; a CANCEL mid-answer, then the same prompt again:
     same output;
  3. ERROR for an empty prompt and one longer than the context (-c), and the
     engine keeps serving; a context that fills up mid-answer ends with END;
  4. temperature > 0: two fresh engines, same --seed, same text;
  5. EOF on stdin: exit 0; a malformed frame: exit 1.
Server level: asm-llm-server --engine llm-asm --engine-arg -m --engine-arg
MODEL --template qwen3: /v1/chat/completions (plain and SSE) returns the CLI's
answer with the CLI's prompt token count; a follow-up turn reports cached
prompt tokens; /v1/models names the model ID.
Qwen3.5 (.asmbin v3, M6): CPU only, and the recurrent DeltaNet state cannot be
rolled back, so the engine reuses the cache only when a prompt extends every
id fed so far: the same prompt again after CANCEL reports 0 cached, and an
HTTP follow-up whose re-rendered history differs from what was fed reports 0.

usage: test_engine.py BIN SERVER --model M.(gguf|asmbin)
"""
import argparse
import json
import re
import select
import signal
import struct
import subprocess
import sys
import time
from urllib.request import Request, urlopen

H = struct.Struct("<IIQ")
BEGIN, NEXT, CANCEL, READY, TOKEN, END, ACK, ERROR = 0x1001, 0x1002, 0x1003, 0x1101, 0x1102, 0x1103, 0x1104, 0x1105
TMPL = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PROMPTS = ("Name the capital of France.", "翻譯成英文：今天天氣很好 🌤️", "List three primes.\nOne per line.")
OK = True


def check(good, msg):
    global OK
    OK &= bool(good)
    print(f"{'ok  ' if good else 'FAIL'} {msg}")


class Engine:
    def __init__(self, bin_, model, *flags):
        self.p = subprocess.Popen([bin_, "--model", "qwen3-test", "-m", model, *flags],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.rid = 0

    def cmd(self, kind, payload=b"", rid=None):
        rid = self.rid if rid is None else rid
        self.p.stdin.write(H.pack(kind, len(payload), rid) + payload)
        self.p.stdin.flush()
        k, n, r = H.unpack(self.p.stdout.read(16))
        assert r == rid, "request id"
        return k, self.p.stdout.read(n)

    def begin(self, text, temp=0.0, max_tokens=64):
        self.rid += 1
        k, d = self.cmd(BEGIN, struct.pack("<If", max_tokens, temp) + text.encode())
        return (k, struct.unpack("<II", d) if k == READY else None)

    def gen(self, limit=64):
        out = b""
        for _ in range(limit):
            k, d = self.cmd(NEXT)
            if k != TOKEN:
                return out, k
            out += d
        return out, TOKEN

    def close(self):
        self.p.stdin.close()
        return self.p.wait(30)


def cli(bin_, model, prompt, flags, n=64):
    p = subprocess.run([bin_, "-m", model, "-p", prompt, "-n", str(n), "--print-tokens", *flags],
                       capture_output=True, check=True)
    err = p.stderr.decode()
    ptoks = re.search(r"PROMPT_TOKENS:([\d,]*)", err)[1].split(",")
    return p.stdout[:-1], len(ptoks)  # CLI ends the answer with "\n"


def is_v3(path):
    with open(path, "rb") as f:
        h = f.read(8)
    return h[:4] == b"ASML" and struct.unpack_from("<I", h, 4)[0] == 3


def abi_tests(a, flags):
    tag = " ".join(flags) or "cpu"
    e = Engine(a.bin, a.model, *flags)
    for pr in PROMPTS:
        want, n = cli(a.bin, a.model, pr, flags)
        k, ready = e.begin(TMPL.format(pr))
        got, end = e.gen()
        # END, or the 64-token cap (the CLI's -n 64 stops at the same place)
        check(k == READY and ready == (n, ready[1]) and got == want and end in (END, TOKEN),
              f"[{tag}] single turn {pr[:24]!r}: READY {ready} (CLI {n} tokens), "
              f"{'same answer as the CLI' if got == want else f'{got!r} vs CLI {want!r}'}")
    # multi-turn prefix reuse vs a fresh engine
    t1 = TMPL.format(PROMPTS[0])
    e.begin(t1)
    a1, _ = e.gen()
    t2 = t1 + a1.decode() + "<|im_end|>\n" + TMPL.format("And of Japan? Then of Italy.")
    k, ready = e.begin(t2)
    a2, _ = e.gen()
    f = Engine(a.bin, a.model, *flags)
    k2, ready2 = f.begin(t2)
    b2, _ = f.gen()
    check((ready[1] > 0 or a.v3) and ready[0] == ready2[0] and ready2[1] == 0 and a2 == b2,
          f"[{tag}] turn 2 reuses {ready[1]}/{ready[0]} KV tokens, answer == fresh engine: {a2[:50]!r}")
    # CANCEL mid-answer, then the same prompt again
    e.begin(t2)
    part, _ = e.gen(3)
    k, d = e.cmd(CANCEL)
    k3, ready3 = e.begin(t2)
    a3, _ = e.gen()
    want3 = 0 if a.v3 else ready3[0] - 1  # v3: the state already holds the prompt
    check(k == ACK and len(part) > 0 and a3 == b2 and ready3[1] == want3,
          f"[{tag}] CANCEL -> ACK, same prompt again: cached {ready3[1]}/{ready3[0]}, same answer")
    # errors, then still serving
    k, _ = e.begin("")
    ke, _ = e.cmd(NEXT)
    check(k == ERROR and ke == ERROR, f"[{tag}] empty prompt -> ERROR, NEXT without a request -> ERROR")
    k, ready = e.begin(TMPL.format(PROMPTS[0]))
    got, _ = e.gen()
    check(k == READY and got == a1, f"[{tag}] serving after errors")
    check(e.close() == 0, f"[{tag}] stdin EOF -> exit 0")
    f.close()
    # small context: too long -> ERROR; fills up -> END
    s = Engine(a.bin, a.model, "-c", "24", *flags)
    k, _ = s.begin(TMPL.format("word " * 40))
    k2, ready = s.begin(TMPL.format(PROMPTS[0]))
    got, end = s.gen(64)
    check(k == ERROR and k2 == READY and end == END and ready[0] + len(got.split()) <= 24 + 8,
          f"[{tag}] -c 24: long prompt -> ERROR; {ready[0]}-token prompt, full context -> END after {got!r}")
    s.close()
    # sampling: same seed, same text
    outs = []
    for _ in range(2):
        s = Engine(a.bin, a.model, "--seed", "7", *flags)
        s.begin(TMPL.format("Write a haiku about rain."), temp=0.8)
        outs.append(s.gen(32)[0])
        s.close()
    check(outs[0] == outs[1] and outs[0], f"[{tag}] temp 0.8, --seed 7 twice: {outs[0][:40]!r}")


def frame_tests(a):
    e = Engine(a.bin, a.model)
    e.p.stdin.write(H.pack(0x7777, 0, 1))
    e.p.stdin.flush()
    check(e.p.wait(30) == 1 and e.p.stdout.read() == b"", "unknown frame kind -> exit 1, no reply")
    e = Engine(a.bin, a.model)
    e.p.stdin.write(H.pack(NEXT, 5, 1) + b"xxxxx")
    e.p.stdin.flush()
    check(e.p.wait(30) == 1, "NEXT with a payload -> exit 1")


def http(port, path, body=None):
    req = Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body else None,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as r:
        return r.read()


def server_tests(a):
    proc = subprocess.Popen([a.server, "--engine", a.bin, "--model", "qwen3-0.6b", "--engine-arg", "-m",
                             "--engine-arg", a.model, "--template", "qwen3", "--host", "127.0.0.1", "--port", "0"],
                            stderr=subprocess.PIPE)
    port = None
    deadline = time.monotonic() + 30
    while port is None and time.monotonic() < deadline:
        if select.select([proc.stderr], [], [], 1)[0]:
            m = re.fullmatch(rb"Listening on port (\d+)\n", proc.stderr.readline())
            port = int(m[1]) if m else None
    try:
        check(port is not None, f"server listening on {port}")
        models = json.loads(http(port, "/v1/models"))
        check(models["data"][0]["id"] == "qwen3-0.6b", "/v1/models: qwen3-0.6b")
        want, n = cli(a.bin, a.model, PROMPTS[0], [])
        msgs = [{"role": "user", "content": PROMPTS[0]}]
        r = json.loads(http(port, "/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 64}))
        content = r["choices"][0]["message"]["content"]
        check(content.encode() == want and r["usage"]["prompt_tokens"] == n,
              f"chat completion == CLI ({r['usage']}): {content!r}")
        raw = http(port, "/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 64,
                                                  "stream": True, "stream_options": {"include_usage": True}})
        events = [json.loads(l[6:]) for l in raw.decode().splitlines() if l.startswith("data: {")]
        text = "".join(c["delta"].get("content", "") for ev in events for c in ev["choices"])
        check(text.encode() == want and raw.rstrip().endswith(b"data: [DONE]"),
              f"SSE stream: {len(events)} events, same text")
        msgs2 = msgs + [{"role": "assistant", "content": content}, {"role": "user", "content": "And of Japan?"}]
        r2 = json.loads(http(port, "/v1/chat/completions", {"messages": msgs2, "temperature": 0, "max_tokens": 64}))
        cached = r2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        check((cached > 0 or a.v3) and "Tokyo" in r2["choices"][0]["message"]["content"],
              f"turn 2: cached {cached}/{r2['usage']['prompt_tokens']}: {r2['choices'][0]['message']['content']!r}")
    finally:
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(10)
    check(rc == 0, f"server SIGTERM -> exit {rc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("server")
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    a.v3 = is_v3(a.model)
    for flags in ([],) if a.v3 else ([], ["--gpu"]):
        abi_tests(a, flags)
    frame_tests(a)
    server_tests(a)
    print("test_engine:", "PASS" if OK else "FAIL")
    sys.exit(0 if OK else 1)


if __name__ == "__main__":
    main()
