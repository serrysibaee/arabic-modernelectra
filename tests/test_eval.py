"""Evaluation code: tokenizer export, task loading, metrics, word alignment, and CPU smoke runs on a tiny model."""
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

transformers = pytest.importorskip("transformers")
spm = pytest.importorskip("sentencepiece")

from araedge.evaluation import metrics as M  # noqa: E402
from araedge.evaluation.finetune import encode_ner, evaluate_task, load_tokenizer, token_words  # noqa: E402
from araedge.evaluation.models import resolve  # noqa: E402
from araedge.evaluation.tasks import Task, load_registry, load_task, select_tasks  # noqa: E402
from araedge.hf_tokenizer import PROBES, make_fast_tokenizer, mismatches, save_fast_tokenizer  # noqa: E402

WORDS = ("كتب الطالب الدرس في المدرسة صباحا وقرأ المعلم القصة الجميلة للأطفال الذين جلسوا بهدوء في الصف الكبير "
         "ثم ذهبوا إلى الحديقة العامة ولعبوا كرة القدم مع أصدقائهم حتى غروب الشمس وعادوا إلى بيوتهم سعداء").split()


def sentences(n, seed=0):
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(4, 14))) for _ in range(n)]


@pytest.fixture(scope="session")
def spm_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("spm")
    text = d / "text.txt"
    lines = sentences(3000) + ["Transformers 2026 DeBERTa ModernBERT 12345 tokens", "قال الإمامُ الشافعيّ: العِلمُ ما نَفَع"]
    text.write_text("\n".join(lines), encoding="utf-8")
    # same options as scripts/train_tokenizer.py
    spm.SentencePieceTrainer.train(
        input=str(text), model_prefix=str(d / "spm"), vocab_size=400, model_type="unigram", character_coverage=0.9999,
        byte_fallback=True, split_digits=True, allow_whitespace_only_pieces=True, normalization_rule_name="nmt_nfkc",
        pad_id=0, pad_piece="[PAD]", bos_id=1, bos_piece="[CLS]", eos_id=2, eos_piece="[SEP]", unk_id=3,
        unk_piece="[UNK]", user_defined_symbols=["[MASK]"], hard_vocab_limit=False, minloglevel=2)
    return d / "spm.model"


@pytest.fixture(scope="session")
def tiny_model(spm_model, tmp_path_factory):
    import torch
    from transformers import DebertaV2Config, DebertaV2Model

    out = tmp_path_factory.mktemp("tiny_model")
    sp = spm.SentencePieceProcessor(model_file=str(spm_model))
    cfg = DebertaV2Config(vocab_size=sp.get_piece_size(), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                          intermediate_size=64, embedding_size=16, relative_attention=True, position_buckets=32,
                          max_position_embeddings=512, pos_att_type=["p2c", "c2p"], position_biased_input=False,
                          type_vocab_size=0, norm_rel_ebd="layer_norm", share_att_key=True, pad_token_id=0)
    torch.manual_seed(0)
    DebertaV2Model(cfg).save_pretrained(out)
    save_fast_tokenizer(spm_model, out)
    return out


# ----------------------------------------------------------------------------- tokenizer
def test_fast_tokenizer_matches_sentencepiece(spm_model):
    tok = make_fast_tokenizer(spm_model)
    texts = list(PROBES) + sentences(300, seed=1) + [" " + s + "\n" for s in sentences(30, seed=2)]
    assert mismatches(tok, spm_model, texts) == []
    ids = tok("مرحبا 😂 ☃")["input_ids"]
    assert tok.unk_token_id not in ids  # byte fallback, not [UNK]
    assert ids[0] == 1 and ids[-1] == 2  # [CLS] ... [SEP], as in pre-training


def test_saved_tokenizer_reloads_as_fast(tiny_model, spm_model):
    tok = transformers.AutoTokenizer.from_pretrained(tiny_model)
    assert tok.is_fast and tok.model_max_length == 8192
    assert mismatches(tok, spm_model, PROBES) == []


# ----------------------------------------------------------------------------- metrics
def test_entities_conll_rules():
    assert M.entities(["B-PER", "I-PER", "O", "B-LOC"]) == {("PER", 0, 2), ("LOC", 3, 4)}
    assert M.entities(["I-PER", "I-PER", "I-LOC", "B-LOC", "I-LOC"]) == {("PER", 0, 2), ("LOC", 2, 3), ("LOC", 3, 5)}
    assert M.entities(["O", "O"]) == set()
    r = M.ner([["B-PER", "I-PER", "O"]], [["B-PER", "O", "O"]])
    assert r["entity_f1"] == 0.0 and r["precision"] == 0.0
    assert M.ner([["B-PER", "O", "B-LOC"]], [["B-PER", "O", "B-ORG"]])["entity_f1"] == pytest.approx(0.5)


def test_entity_f1_matches_seqeval():
    seqeval = pytest.importorskip("seqeval.metrics")
    rng = random.Random(0)
    tags = ["O", "O", "O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
    gold = [[rng.choice(tags) for _ in range(rng.randint(1, 15))] for _ in range(300)]
    pred = [[t if rng.random() < 0.7 else rng.choice(tags) for t in g] for g in gold]
    assert M.ner(gold, pred)["entity_f1"] == pytest.approx(seqeval.f1_score(gold, pred), abs=1e-9)


def test_classification_f1_labels():
    names = ["NEG", "NEU", "POS"]
    r = M.classification([0, 1, 2, 2], [0, 0, 2, 1], names, f1_labels=["NEG", "POS"])
    assert r["accuracy"] == 0.5
    assert r["macro_f1"] == pytest.approx((2 / 3 + 2 / 3) / 2)  # F1-PN ignores NEU
    assert M.multilabel([[1, 0], [0, 0]], [[1, 0], [0, 0]])["jaccard"] == 1.0


# ----------------------------------------------------------------------------- tasks
def _write(path, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path)


def test_load_task_single_carves_stratified_dev(tmp_path):
    texts = sentences(200)
    labels = ["pos" if i % 4 else "neg" for i in range(200)]
    _write(tmp_path / "train.parquet", {"t": texts, "y": labels})
    _write(tmp_path / "test.parquet", {"t": texts[:20], "y": labels[:20]})
    task = Task(name="x", kind="single", path=str(tmp_path), files={"train": "train.parquet", "test": "test.parquet"},
                text="t", label="y", dev_fraction=0.1)
    data, names, info = load_task(task)
    assert names == ["neg", "pos"] and info["dev_from_train"]
    assert len(data["train"]) + len(data["dev"]) == 200 and len(data["dev"]) == 20
    assert sum(e["label"] == 0 for e in data["dev"]) == 5  # stratified: 25% neg


def test_load_task_ner_word_rows(tmp_path):
    words = ["كتب", "محمد", "في", "الرياض", ".", "ذهب", "علي", "."]
    tags = ["O", "B-PERS", "O", "B-LOC", "O", "O", "B-PERS", "O"]
    for split in ("train", "test"):
        _write(tmp_path / f"{split}.parquet", {"word": words, "tag": tags})
    task = Task(name="n", kind="ner", path=str(tmp_path), files={"train": "train.parquet", "test": "test.parquet"},
                tokens="word", tags="tag", word_rows=True, dev_fraction=0.5)
    data, names, _ = load_task(task)
    assert names[0] == "O" and set(names) == {"O", "B-LOC", "B-PERS"}
    assert [len(e["words"]) for e in data["test"]] == [5, 3]  # sentences end at "."


def test_registry_and_model_sets_resolve():
    tasks, suites = load_registry()
    for s in suites:
        assert select_tasks(s, tasks, suites)
    assert select_tasks("ner,anercorp,xnli", tasks, suites) == ["anercorp", "wikiann", "xnli"]
    for t in tasks.values():
        assert t.revision, f"{t.name}: pin a dataset revision"
    names = [m["name"] for m in resolve("main")]
    assert names[0] == "AraEdge-M-HQ" and len(names) == len(set(names))


# ----------------------------------------------------------------------------- alignment and smoke runs
def test_token_words_and_ner_chunking(tiny_model):
    tok = load_tokenizer(tiny_model)
    words = sentences(1, seed=5)[0].split() * 6  # long enough to need several chunks at max_len 24
    tags = [i % 3 for i in range(len(words))]
    feats = encode_ner(tok, [{"words": words, "tags": tags}], max_len=24)
    assert len(feats) > 1 and all(len(f["input_ids"]) <= 24 for f in feats)
    covered = []
    for f in feats:
        _, a, n, first = f["_ner"]
        assert sorted(first) == list(range(n))  # every word of the chunk has a first token
        for w, t in first.items():
            assert f["labels"][t] == tags[a + w]
        assert sum(x != -100 for x in f["labels"]) == n
        covered += range(a, a + n)
    assert covered == list(range(len(words)))
    # a token that starts on the space before its word belongs to that word
    assert token_words([(0, 0), (3, 7), (7, 9)], [(0, 3), (4, 9)]) == [-1, 1, 1]


def test_finetune_smoke_and_resume(tiny_model, tmp_path):
    import torch

    texts = sentences(120, seed=3)
    labels = [int("الطالب" in t) for t in texts]
    _write(tmp_path / "d/train.parquet", {"text": texts[:100], "label": labels[:100]})
    _write(tmp_path / "d/test.parquet", {"text": texts[100:], "label": labels[100:]})
    task = Task(name="toy", kind="single", path=str(tmp_path / "d"), files={"train": "train.parquet", "test": "test.parquet"},
                text="text", label="label", max_len=32, epochs=1, batch_size=16)
    data, names, info = load_task(task)
    out = tmp_path / "res"
    s = evaluate_task(str(tiny_model), "tiny", task, data, names, info, [1e-3, 3e-4], 2, out, torch.device("cpu"),
                      log=lambda *_: None)
    assert s["seeds"] == 2 and 0.0 <= s["test_mean"] <= 1.0 and s["best_lr"] in (1e-3, 3e-4)
    runs = sorted(p.name for p in out.glob("lr*_seed*.json"))
    assert len(runs) == 3  # 2 LRs at seed 0 + 1 more seed at the best LR
    stamp = {p: p.stat().st_mtime_ns for p in out.glob("lr*.json")}
    evaluate_task(str(tiny_model), "tiny", task, data, names, info, [1e-3, 3e-4], 2, out, torch.device("cpu"),
                  log=lambda *_: None)
    assert stamp == {p: p.stat().st_mtime_ns for p in out.glob("lr*.json")}  # resumed, nothing retrained
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["task"] == "toy"


def test_ner_and_multilabel_smoke(tiny_model, tmp_path):
    import torch

    rng = random.Random(0)
    sents = [s.split() for s in sentences(60, seed=4)]
    tag_of = {w: ("B-LOC" if w in ("المدرسة", "الحديقة") else "O") for w in WORDS}
    _write(tmp_path / "n/train.parquet", {"tokens": sents[:50], "tags": [[tag_of[w] for w in s] for s in sents[:50]]})
    _write(tmp_path / "n/test.parquet", {"tokens": sents[50:], "tags": [[tag_of[w] for w in s] for s in sents[50:]]})
    ner = Task(name="toy_ner", kind="ner", path=str(tmp_path / "n"), files={"train": "train.parquet", "test": "test.parquet"},
               tokens="tokens", tags="tags", max_len=32, epochs=1, batch_size=8, metric="entity_f1")
    data, names, info = load_task(ner)
    s = evaluate_task(str(tiny_model), "tiny", ner, data, names, info, [1e-3], 1, tmp_path / "rn", torch.device("cpu"),
                      log=lambda *_: None)
    assert 0.0 <= s["test_mean"] <= 1.0

    texts = sentences(40, seed=6)
    cols = {"text": texts, "a": [rng.random() < 0.5 for _ in texts], "b": [rng.random() < 0.3 for _ in texts]}
    _write(tmp_path / "m/train.parquet", cols)
    _write(tmp_path / "m/test.parquet", cols)
    ml = Task(name="toy_ml", kind="multilabel", path=str(tmp_path / "m"), files={"train": "train.parquet", "test": "test.parquet"},
              text="text", label_columns=["a", "b"], max_len=32, epochs=1, batch_size=8, metric="jaccard")
    data, names, info = load_task(ml)
    s = evaluate_task(str(tiny_model), "tiny", ml, data, names, info, [1e-3], 1, tmp_path / "rm", torch.device("cpu"),
                      log=lambda *_: None)
    assert 0.0 <= s["test_mean"] <= 1.0


def test_contrastive_smoke(tiny_model, tmp_path):
    pytest.importorskip("sentence_transformers")
    import torch

    from araedge.evaluation.embedding import train_contrastive

    s = sentences(96, seed=7)
    data = tmp_path / "triples.parquet"
    pq.write_table(pa.table({"query": s[:32], "positive": s[32:64], "negative": s[64:]}), data)
    out = train_contrastive(str(tiny_model), data, tmp_path / "st", torch.device("cpu"), lr=1e-3, batch_size=8,
                            max_query=16, max_passage=32, log=lambda *_: None)
    from sentence_transformers import SentenceTransformer

    emb = SentenceTransformer(str(out), device="cpu").encode(["كتب الطالب", "ذهب المعلم"])
    assert emb.shape == (2, 32)
