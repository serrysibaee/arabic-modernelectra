"""Task definitions and loading.

Every task is turned into lists of plain examples:
    single / regression   {"text", "label"}
    pair                  {"text", "text_pair", "label"}
    multilabel            {"text", "label": [0/1 per class]}
    ner                   {"words": [...], "tags": [tag ids]}
Labels are integer ids into `Task.label_names` (except regression, which keeps floats).
"""
from __future__ import annotations

import fnmatch
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

KINDS = ("single", "pair", "multilabel", "regression", "ner")
SENTENCE_END = {".", "!", "?", "؟"}


@dataclass
class Task:
    name: str
    kind: str
    files: dict
    repo: str | None = None
    path: str | None = None
    revision: str | None = None
    text: str | None = None
    text_pair: str | None = None
    label: str | None = None
    label_names: list | None = None
    label_columns: list | None = None
    tokens: str | None = None
    tags: str | None = None
    tag_names: list | None = None
    word_rows: bool = False
    metric: str = "accuracy"
    f1_labels: list | None = None
    max_len: int = 128
    epochs: int = 3
    batch_size: int = 32
    max_train: int | None = None
    dev_fraction: float = 0.1
    split_seed: int = 1234
    group: str = ""
    cite: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind must be one of {KINDS}, not {self.kind!r}")
        if not (self.repo or self.path):
            raise ValueError(f"{self.name}: give `repo:` (Hugging Face dataset) or `path:` (local directory)")
        if "train" not in self.files or "test" not in self.files:
            raise ValueError(f"{self.name}: `files` needs at least train and test")


def load_registry(path="configs/eval/tasks.yaml") -> tuple[dict[str, Task], dict[str, list[str]]]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    known = set(Task.__dataclass_fields__)
    tasks = {}
    for name, spec in cfg["tasks"].items():
        spec = dict(spec)
        extra = {k: spec.pop(k) for k in list(spec) if k not in known}
        tasks[name] = Task(name=name, extra=extra, **spec)
    suites = cfg.get("suites", {})
    for s, names in suites.items():
        missing = [n for n in names if n not in tasks]
        if missing:
            raise ValueError(f"suite {s} lists unknown tasks {missing}")
    return tasks, suites


def select_tasks(spec: str, tasks: dict, suites: dict) -> list[str]:
    """'default' / 'quick' / 'xnli,labr' / 'ner,labr' -> task names (suites expand, order kept, no duplicates)."""
    out = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        names = suites.get(part, [part])
        for n in names:
            if n not in tasks:
                raise ValueError(f"unknown task or suite {n!r}; known: {sorted(tasks)} / suites {sorted(suites)}")
            if n not in out:
                out.append(n)
    return out


# ----------------------------------------------------------------------------- reading files
def _local_files(task: Task, cache_dir=None) -> Path:
    if task.path:
        return Path(task.path)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(task.repo, repo_type="dataset", revision=task.revision, cache_dir=cache_dir,
                                  allow_patterns=list(task.files.values())))


def _read_table(paths: list[Path]) -> dict[str, list]:
    import pyarrow as pa
    import pyarrow.csv as pacsv
    import pyarrow.json as pajson
    import pyarrow.parquet as pq

    tables = []
    for p in paths:
        s = p.suffix.lower()
        if s == ".parquet":
            tables.append(pq.read_table(p))
        elif s in (".jsonl", ".json"):
            tables.append(pajson.read_json(p))
        elif s in (".csv", ".tsv"):
            tables.append(pacsv.read_csv(p, parse_options=pacsv.ParseOptions(delimiter="\t" if s == ".tsv" else ",")))
        else:
            raise ValueError(f"unsupported file type {p}")
    return pa.concat_tables(tables, promote_options="default").to_pydict()


def _glob(root: Path, pattern: str) -> list[Path]:
    hits = sorted(p for p in root.rglob("*") if p.is_file()
                  and fnmatch.fnmatch(p.relative_to(root).as_posix(), pattern))
    if not hits:
        raise FileNotFoundError(f"no file matches {pattern!r} under {root}")
    return hits


# ----------------------------------------------------------------------------- examples
def _norm_text(x) -> str:
    return "" if x is None else str(x).strip()


def _sentences_from_rows(words, tags):
    sents, cur_w, cur_t = [], [], []
    for w, t in zip(words, tags):
        if w is None or not str(w).strip():
            if cur_w:
                sents.append((cur_w, cur_t))
            cur_w, cur_t = [], []
            continue
        cur_w.append(str(w).strip())
        cur_t.append(t)
        if cur_w[-1] in SENTENCE_END:
            sents.append((cur_w, cur_t))
            cur_w, cur_t = [], []
    if cur_w:
        sents.append((cur_w, cur_t))
    return sents


def _raw_examples(task: Task, cols: dict) -> list[dict]:
    """One split's columns -> examples with raw (unmapped) labels."""
    def col(name):
        if name not in cols:
            raise KeyError(f"{task.name}: column {name!r} not found; columns are {sorted(cols)}")
        return cols[name]

    if task.kind == "ner":
        if task.word_rows:
            pairs = _sentences_from_rows(col(task.tokens), col(task.tags))
        else:
            pairs = list(zip(col(task.tokens), col(task.tags)))
        out = []
        for ws, ts in pairs:
            keep = [(str(w).strip(), t) for w, t in zip(ws, ts) if w is not None and str(w).strip()]
            if keep:
                out.append({"words": [w for w, _ in keep], "tags": [t for _, t in keep]})
        return out
    n = len(col(task.text))
    out = []
    for i in range(n):
        ex = {"text": _norm_text(cols[task.text][i])}
        if task.kind == "pair":
            ex["text_pair"] = _norm_text(col(task.text_pair)[i])
        if task.kind == "multilabel":
            ex["label"] = [1.0 if bool(cols[c][i]) else 0.0 for c in task.label_columns]
        else:
            ex["label"] = col(task.label)[i]
            if ex["label"] is None:
                continue
        out.append(ex)
    return out


def _stratified_split(examples, fraction, seed, key):
    by = defaultdict(list)
    for i, ex in enumerate(examples):
        by[key(ex)].append(i)
    rng = random.Random(seed)
    dev = set()
    for _, idx in sorted(by.items(), key=lambda kv: str(kv[0])):
        rng.shuffle(idx)
        k = max(1, round(len(idx) * fraction)) if len(idx) > 1 else 0
        dev.update(idx[:k])
    return [e for i, e in enumerate(examples) if i not in dev], [e for i, e in enumerate(examples) if i in dev]


def _label_key(task):
    if task.kind in ("single", "pair"):
        return lambda ex: str(ex["label"])
    return lambda ex: 0  # plain random split


def load_task(task: Task, cache_dir=None) -> tuple[dict[str, list[dict]], list | None, dict]:
    """-> ({"train", "dev", "test"}: examples, label_names (None for regression), info)."""
    root = _local_files(task, cache_dir)
    raw = {split: _raw_examples(task, _read_table(_glob(root, pat))) for split, pat in task.files.items()}
    info = {"dev_from_train": "dev" not in raw}
    if "dev" not in raw:
        raw["train"], raw["dev"] = _stratified_split(raw["train"], task.dev_fraction, task.split_seed, _label_key(task))
    if task.max_train and len(raw["train"]) > task.max_train:
        rng = random.Random(task.split_seed)
        raw["train"] = rng.sample(raw["train"], task.max_train)
        info["max_train"] = task.max_train

    names = None
    if task.kind in ("single", "pair"):
        names = [str(x) for x in task.label_names] if task.label_names else None
        # the label inventory comes from all splits (a class missing from train must not crash the test split)
        values = sorted({ex["label"] for exs in raw.values() for ex in exs}, key=lambda v: (isinstance(v, str), v))
        if names is None:
            names = [str(v) for v in values]
            index = {v: i for i, v in enumerate(values)}
        elif all(isinstance(v, int) for v in values):  # integer labels index label_names directly
            index = {i: i for i in range(len(names))}
        else:
            index = {n: i for i, n in enumerate(names)}
        for split, exs in raw.items():
            for ex in exs:
                key = ex["label"] if ex["label"] in index else str(ex["label"])
                if key not in index:
                    raise ValueError(f"{task.name}/{split}: label {ex['label']!r} not in {names}")
                ex["label"] = index[key]
    elif task.kind == "multilabel":
        names = list(task.label_columns)
    elif task.kind == "regression":
        for exs in raw.values():
            for ex in exs:
                ex["label"] = float(ex["label"])
    elif task.kind == "ner":
        if task.tag_names:
            names = list(task.tag_names)
            for split, exs in raw.items():
                for ex in exs:
                    if any(not isinstance(t, int) or not 0 <= t < len(names) for t in ex["tags"]):
                        raise ValueError(f"{task.name}/{split}: tag ids outside tag_names")
        else:
            seen = sorted({str(t) for exs in raw.values() for ex in exs for t in ex["tags"]})
            names = ["O"] + [t for t in seen if t != "O"]
            index = {t: i for i, t in enumerate(names)}
            for exs in raw.values():
                for ex in exs:
                    ex["tags"] = [index[str(t)] for t in ex["tags"]]
    info.update({s: len(v) for s, v in raw.items()})
    return {s: raw[s] for s in ("train", "dev", "test")}, names, info
