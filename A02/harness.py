"""A02: deterministic agent for comparing two SMILES via MCP stdio."""
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

PROTOCOL = "2025-06-18"
PIPES = {"smiles_to_inchi": "smiles", "inchi_to_inchikey": "inchi"}
SIMILARITY = "chemcrow_similarity"
KEY = re.compile(r"[A-Z]{14}-[A-Z]{8}SA-[A-Z]")
REQUEST = "Сравни два SMILES по полным Standard InChIKey.\n"


class ToolFailure(RuntimeError):
    """Transport failures or unexpected chemistry results are not input labels."""


class InvalidSmiles(ValueError):
    pass


class StdioClient:
    """One outstanding request at a time, with a bounded wait for each result."""

    def __init__(self, process, backend="manual"):
        self.process = process
        self.backend = backend
        self.sequence = 0
        self.inbox = queue.Queue()
        self.reader = threading.Thread(target=self._receive, daemon=True)
        self.reader.start()

    def _receive(self):
        for line in self.process.stdout:
            self.inbox.put(line)
        self.inbox.put(None)

    def send(self, message):
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.process.stdin.flush()

    def rpc(self, method, params, timeout=10):
        self.sequence += 1
        self.send({"method": method, "id": self.sequence, "params": params})
        try:
            line = self.inbox.get(timeout=timeout)
        except queue.Empty as exc:
            self.process.kill()
            raise ToolFailure("timeout") from exc
        if not line:
            raise ToolFailure("server_stopped")
        reply = json.loads(line)
        if reply.get("id") != self.sequence or reply.get("jsonrpc") != "2.0":
            raise ToolFailure("unexpected_reply")
        if "error" in reply:
            raise ToolFailure(reply["error"]["message"])
        return reply["result"]

    def initialize(self):
        hello = self.rpc("initialize", {
            "protocolVersion": PROTOCOL, "capabilities": {},
            "clientInfo": {"name": "a02-client", "version": "1.0"},
        }, timeout=180)  # Initial imports can be slow on a fresh Windows environment.
        if hello["protocolVersion"] != PROTOCOL or "tools" not in hello["capabilities"]:
            raise ToolFailure("protocol_mismatch")
        self.send({"method": "notifications/initialized"})
        listing = self.rpc("tools/list", {})
        names = {item["name"] for item in listing["tools"]}
        expected = set(PIPES)
        if self.backend == "chemcrow":
            expected.add(SIMILARITY)
        if names != expected or len(listing["tools"]) != len(expected):
            raise ToolFailure("unexpected_tool_catalog")
        # Reuse the server's actual schemas without another tools/list round trip.
        self.tool_specs = tuple(listing["tools"])
        return hello["serverInfo"]

    def call(self, name, value):
        if name not in PIPES:
            raise ToolFailure("unknown_tool")
        result = self.rpc("tools/call", {"name": name, "arguments": {PIPES[name]: value}})
        answer = result["content"][0]["text"]
        if result.get("isError"):
            if name == "smiles_to_inchi" and answer == "invalid_smiles":
                raise InvalidSmiles(answer)
            raise ToolFailure(answer)
        if name == "smiles_to_inchi" and not answer.startswith("InChI=1S/"):
            raise ToolFailure("bad_inchi")
        if name == "inchi_to_inchikey" and not KEY.fullmatch(answer):
            raise ToolFailure("bad_key")
        return answer

    def similarity(self, a, b):
        """Only available in the extended backend. Never split salts at a dot."""
        if self.backend != "chemcrow":
            raise ToolFailure("similarity_not_enabled")
        res = self.rpc("tools/call", {"name": SIMILARITY, "arguments": {"a": a, "b": b}})
        if res.get("isError"):
            raise ToolFailure("chemcrow_failed")
        try:
            score = float(res["content"][0]["text"])
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ToolFailure("invalid_score") from exc
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ToolFailure("invalid_score")
        return score


@contextmanager
def connection(project, backend="manual", *, python_executable=None):
    """Select a trusted server entry point while preserving the original default."""
    servers = {"manual": "mcp_inchi_server.py", "fastmcp": "fastmcp_inchi_server.py",
               "chemcrow": "chemcrow_server.py"}
    if backend not in servers:
        raise ValueError("unknown_backend")
    server = Path(project).resolve() / servers[backend]
    if not server.is_file():
        raise FileNotFoundError(server)
    # Pass only OS and Python runtime settings to the child process.
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE",
               "APPDATA", "LOCALAPPDATA", "LANG", "LD_LIBRARY_PATH", "CONDA_PREFIX"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    with subprocess.Popen(
        [str(python_executable or sys.executable), "-u", str(server)], cwd=server.parent, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
    ) as process:
        client = StdioClient(process, backend)
        try:
            client.info = client.initialize()
            yield client
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            client.reader.join(timeout=2)


def make_prompt(a, b):
    return REQUEST + json.dumps({"a": a, "b": b}, ensure_ascii=False)


def parse_prompt(prompt):
    if not isinstance(prompt, str) or not prompt.startswith(REQUEST) or len(prompt) > 4096:
        raise ValueError("unsupported_prompt")
    pair = json.loads(prompt[len(REQUEST):])
    if not isinstance(pair, dict) or set(pair) != {"a", "b"}:
        raise ValueError("expected_two_fields")
    if any(not isinstance(value, str) for value in pair.values()):
        raise ValueError("expected_strings")
    return pair


class ComparisonAgent:
    """A fixed policy. Only the skill can be cached, never molecules or results."""

    def __init__(self, client, project, cache_skill=False):
        self.client = client
        self.skill_file = Path(project) / "skills" / "compare" / "SKILL.md"
        self.cache_skill = cache_skill
        self.pipeline = None

    def list_skills(self):
        return ["compare"] if self.skill_file.is_file() else []

    def load_skill(self, name):
        if name != "compare":
            raise ValueError("unknown_skill")
        text = self.skill_file.read_text(encoding="utf-8")
        metadata = text.split("---", 2)[1]
        fields = dict(line.split(": ", 1) for line in metadata.splitlines() if ": " in line)
        steps = tuple(step.strip() for step in fields["pipeline"].split(","))
        if fields["name"] != name or steps != tuple(PIPES):
            raise ToolFailure("unapproved_skill")
        return steps

    def run(self, prompt):
        started = perf_counter()
        pair = parse_prompt(prompt)
        events = []
        keys = {}

        def invoke(name, field, function, *args):
            # The compare skill has six steps. Only an optional post-check may follow.
            if len(events) >= (7 if name == SIMILARITY else 6):
                raise ToolFailure("call_budget_exceeded")
            before = perf_counter()
            event = {"step": len(events) + 1, "tool": name, "field": field, "status": "ok"}
            events.append(event)
            try:
                return function(*args)
            except InvalidSmiles:
                event["status"] = "invalid_smiles"
                raise
            except Exception:
                event["status"] = "error"
                raise
            finally:
                event["ms"] = round(1000 * (perf_counter() - before), 4)

        if self.pipeline is None:
            available = invoke("list_skills", "", self.list_skills)
            if "compare" not in available:
                raise ToolFailure("skill_missing")
            pipeline = invoke("load_skill", "", self.load_skill, "compare")
            if self.cache_skill:
                self.pipeline = pipeline
        else:
            pipeline = self.pipeline

        invalid_field = ""
        for field in ("a", "b"):
            value = pair[field]
            try:
                for tool in pipeline:
                    value = invoke(tool, field, self.client.call, tool, value)
            except InvalidSmiles:
                invalid_field = field
                break
            keys[field] = value

        if invalid_field:
            label = prefix_label = "invalid"
        else:
            label = "same" if keys["a"] == keys["b"] else "different"
            prefix_label = "same" if keys["a"][:14] == keys["b"][:14] else "different"
        extra = {}
        if getattr(self.client, "backend", "manual") == "chemcrow":
            # Keep the original label even when both fingerprints happen to coincide.
            extra["tanimoto"] = None
            if not invalid_field:
                extra["tanimoto"] = invoke(SIMILARITY, "ab", self.client.similarity,
                                           pair["a"], pair["b"])
        return {
            **extra,
            "label": label, "prefix": prefix_label, "invalid_field": invalid_field,
            "key_a": keys.get("a", ""), "key_b": keys.get("b", ""),
            "calls": len(events), "chem_calls": sum(
                e["tool"] in PIPES or e["tool"] == SIMILARITY for e in events),
            "skill_loads": sum(e["tool"] == "load_skill" for e in events),
            "ms": round(1000 * (perf_counter() - started), 4), "events": events,
        }
