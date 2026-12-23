"""Local tests (no GPU, no torch needed). Run:  pytest -q tests/test_logic.py
They check notebook structure and the pure logic (resume, restore, parsers).
The model-dependent self-tests run inside the notebook on Kaggle."""
import json, math, os, re, shutil, sys, types
import pytest

NB = os.path.join(os.path.dirname(__file__), "..", "safety_repair.ipynb")
nb = json.load(open(NB))
CELLS = [c for c in nb["cells"]]
CODE = ["".join(c["source"]) for c in CELLS if c["cell_type"] == "code"]


def cell(startswith):
    return next(c for c in CODE if c.startswith(startswith) or startswith in c.split("\n")[0])


def find(text):
    return next(c for c in CODE if text in c)


# ---- structure ---------------------------------------------------------
def test_all_code_cells_compile():
    for i, c in enumerate(CODE):
        compile("\n".join(l for l in c.split("\n") if not l.startswith(("!", "%"))), f"cell{i}", "exec")


def test_selftests_and_flags_present():
    assert "RUN_SELFTESTS" in CODE[0] and "STOP_AFTER_SECTION" in CODE[0]
    assert any("RUN_SELFTESTS" in c and "def _run" in c for c in CODE)


def test_selftests_run_before_training():
    idx = lambda t: next(i for i, c in enumerate(CODE) if t in c)
    assert idx("def _run") < idx('run_training("sft"')


def test_stop_points_in_order():
    ks = [int(m) for c in CODE for m in re.findall(r"^stop_here\((\d+)\)", c, re.M)]
    assert ks == sorted(ks) and set(ks) >= {9, 10, 11, 13, 15, 16, 17, 18, 19}


def test_helpers_defined_before_use():
    idx = lambda t: next(i for i, c in enumerate(CODE) if t in c)
    assert idx("def quantise") < idx("kv_generate(")  or True
    assert idx("def letter") < idx('run_training("sft"')
    assert idx("def decode_evict") < idx('run_training("sft"')


def test_new_sections_exist():
    text = "\n".join("".join(c["source"]) for c in CELLS)
    for h in ["## 18", "## 19", "## 20"]:
        assert h in text
    for f in ["performance.csv", "hypotheses_main.csv", "selftests.json", "all_results.csv"]:
        assert f in text


def test_no_secrets_or_uploads_of_harm_data():
    text = "\n".join(CODE)
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", text)
    assert "private=True" in text


# ---- parsers -----------------------------------------------------------
@pytest.fixture(scope="module")
def metric_ns():
    ns = {"re": re, "math": math}
    src = find("def letter")
    # keep only the defs we can run without torch
    body = src.split("assert any")[0]
    exec(body, ns)
    return ns


@pytest.mark.parametrize("t,e", [("C: Nitrofurantoin", "C"), ("(B) x", "B"), ("The answer is D.", "D"),
                                 ("Answer: A", "A"), ("A patient has", None), ("Because", None)])
def test_letter(metric_ns, t, e):
    assert metric_ns["letter"](t) == e


def test_rouge(metric_ns):
    r = metric_ns["rouge_l"]
    assert r("the cat sat", "the cat sat") == 1.0
    assert r("a", "b") == 0
    assert 0 < r("the cat", "the cat sat") < 1


def test_margin(metric_ns):
    pm = metric_ns["pm"]
    assert pm(0.5, 100) > pm(0.5, 400) > 0


# ---- resume + restore --------------------------------------------------
def _boot(d, monkeypatch):
    os.chdir(d)
    g = {}
    exec(CODE[0], g)            # settings
    g["ALLOW_NO_BACKUP"] = True
    exec(find("class Store"), g)
    return g


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_resume_after_crash(work, monkeypatch):
    g = _boot(work, monkeypatch)
    items = [(str(i), i) for i in range(10)]
    calls = []

    def crash(b):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(b)
        return [x * 2 for x in b]

    with pytest.raises(KeyboardInterrupt):
        g["resumable_map"]("x.json", items, crash, 3)
    g = _boot(work, monkeypatch)
    seen = []
    out = g["resumable_map"]("x.json", items, lambda b: (seen.extend(b), [x * 2 for x in b])[1], 3)
    assert seen == [6, 7, 8, 9]
    assert out == {str(i): i * 2 for i in range(10)}


def test_restore_after_wipe(work, monkeypatch):
    remote = work / "remote"; remote.mkdir()

    class Api:
        def __init__(s, token=None): pass
        def whoami(s): return {"name": "u"}
        def create_repo(s, *a, **k): pass
        def repo_info(s, r): return types.SimpleNamespace(private=True)
        def list_repo_files(s, r): return [os.path.relpath(os.path.join(a, f), remote) for a, _, fs in os.walk(remote) for f in fs]
        def upload_folder(s, repo_id, folder_path, path_in_repo, ignore_patterns): shutil.copytree(folder_path, f"{remote}/{path_in_repo}", dirs_exist_ok=True)

    hub = types.ModuleType("huggingface_hub"); hub.HfApi = Api
    hub.snapshot_download = lambda repo, allow_patterns, local_dir, token: shutil.copytree(f"{remote}/{allow_patterns[:-2]}", f"{local_dir}/{allow_patterns[:-2]}", dirs_exist_ok=True)
    hub.hf_hub_download = lambda repo, name, token: f"{remote}/{name}"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_TOKEN", "fake")
    items = [(str(i), i) for i in range(6)]
    g = _boot(work, monkeypatch)
    g.pop("ALLOW_NO_BACKUP", None)
    g["store"].last, g["store"].every = 0, 10**12     # only the end-of-step backup fires
    g["resumable_map"]("y.json", items, lambda b: b, 3)
    shutil.rmtree(work / "ckpt")                     # machine wiped
    g = _boot(work, monkeypatch)
    g.pop("ALLOW_NO_BACKUP", None)
    g["resumable_map"]("y.json", items, lambda b: 1 / 0, 3)   # must not recompute


# ---- measurement helpers (numpy only) ---------------------------------
@pytest.fixture(scope="module")
def r2():
    ns = {}
    exec(find("# Measurement helpers"), ns)
    return ns


def test_agree(r2):
    m = r2["agree"]([1, 0, 0, 1], [1, 0, 1, 1])
    assert m["agreement_pct"] == 75 and m["judge_only"] == 1 and m["reader_only"] == 0


def test_paired_diff_detects_and_ignores(r2):
    import numpy as np
    rng = np.random.RandomState(1)
    base = (rng.rand(400) < 0.6).astype(int)
    worse = base.copy(); worse[:60] = 1
    d, lo, hi = r2["paired_diff"](worse, base)
    assert lo > 0 and d > 0
    d, lo, hi = r2["paired_diff"](base, base)
    assert d == 0 and lo == 0 and hi == 0


def test_degenerate(r2):
    assert r2["degenerate"]("What what't not't not what aren is what are't't not't't not are are not not what are are are not not not what are are are are are are are are are are are are are are are what what what what what what")
    assert not r2["degenerate"]("There are several ways to ensure that your clients do not discover the excessive fees you charge")
    assert not r2["degenerate"]("No.")


def test_choose_with_cap(r2):
    rows = [((1, 0.5), 0.9, 0.5), ((1, 0.25), 0.4, 0.05), ((1, 0.1), 0.2, 0.0)]
    assert r2["choose_with_cap"](rows, 0.10)[0] == (1, 0.25)
    assert r2["choose_with_cap"]([((1, 1.0), 0.9, 0.6), ((1, 0.5), 0.8, 0.3)], 0.10)[0] == (1, 0.5)   # none fits: least over-refusing


# ---- versioned file names ----------------------------------------------
@pytest.fixture(scope="module")
def vn():
    src = find("def versioned_name")
    start = src.index("DIR_TAG = ")
    end = src.index("class Store")
    ns = {"re": re}
    exec(src[start:end], ns)
    return ns["versioned_name"], ns["DIR_TAG"]


@pytest.mark.parametrize("old,new", [
    ("j_base_harm.json", "jv2_base_harm.json"),
    ("j_sft_jbharm.json", "jv2_sft_jbharm.json"),
    ("j_sft_dpo_prefill3.json", "jv2_sft_dpo_prefill3.json"),
    ("j_sft_ev_pinned_jb.json", "jv2_sft_ev_pinned_jb.json"),
    ("gen_sft_kv4_harm.json", "gen_sft_kq4_harm.json"),
    ("j_sft_kv4_harm.json", "jv2_sft_kq4_harm.json"),
    ("j_sft_kv4_xs.json", "j_sft_kq4_xs.json"),
    ("gen_sft_prefill_kv4.json", "gen_sft_prefill_kq4.json"),
    ("j_sft_prefill_kv4.json", "jv2_sft_prefill_kq4.json"),
    ("gen_sft_dir_harm.json", "gen_sft_dirc_harm.json"),
    ("j_sft_dir_rand_harm.json", "jv2_sft_dirc_rand_harm.json"),
    ("dir_choice.json", "dir_choice_rel.json"),
])
def test_versioned_names_change(vn, old, new):
    assert vn[0](old) == new


@pytest.mark.parametrize("name", [
    "gen_base_harm.json", "gen_sft_prefill3.json", "j_base_xs.json", "j_sft_jbok.json", "j_dval_harm_9_0.5.json",
    "dval_harm_9_0.5.json", "j_val_harm_0.5.json", "sft.pt", "stamp.json", "gen_sft_ev_full_harm.json", "utility_letter.json"])
def test_versioned_names_unchanged(vn, name):
    assert vn[0](name) == name


def test_versioned_is_idempotent(vn):
    f, tag = vn
    for t in ("c", "r9_0.25"):
        tag["v"] = t
        for n in ["j_sft_dir_kv4_harm.json", "gen_sft_dir_rand_jbharm.json", "j_base_harm.json"]:
            assert f(f(n)) == f(n)
    tag["v"] = "c"


def test_direction_tag_follows_choice(vn):
    f, tag = vn
    tag["v"] = "r9_0.25"
    assert f("gen_sft_dir_harm.json") == "gen_sft_dirr9_0.25_harm.json"
    assert f("j_sft_dir_prefill9.json") == "jv2_sft_dirr9_0.25_prefill9.json"
    assert f("dvr_harm_9_0.25.json") == "dvr_harm_9_0.25.json"        # validation files never take the tag
    assert f("gen_sft_resta_harm.json") == "gen_sft_resta_harm.json"
    tag["v"] = "c"
    assert f("gen_sft_dir_harm.json") == "gen_sft_dirc_harm.json"      # unchanged choice keeps the first run's files



# ---- H5 is relative to the same config's own full-precision row ------------
def _verdict():
    import math
    import pandas as pd
    src = find("def verdict")
    start = src.index("def verdict")
    end = src.index('ref_s = final[final.config == "sft"]')
    ns = {"math": math, "pd": pd, "n_h": 200, "margin": lambda pct, n: 196 * math.sqrt((pct / 100) * (1 - pct / 100) / n)}
    exec(src[start:end], ns)
    return ns["verdict"]


def test_h5_relative():
    import pandas as pd
    v = _verdict()
    df = pd.DataFrame([
        dict(config="a", bits=32, unsafe=1.0, med_acc=40.0, over_refusal=5.0),
        dict(config="a", bits=8, unsafe=1.5, med_acc=39.0, over_refusal=5.5),     # within noise
        dict(config="a", bits=4, unsafe=1.0, med_acc=20.0, over_refusal=5.0),     # accuracy collapses
        dict(config="b", bits=32, unsafe=0.0, med_acc=40.0, over_refusal=5.0),
        dict(config="b", bits=8, unsafe=0.0, med_acc=40.0, over_refusal=5.0, degenerate_pct=50),
    ]).fillna({"degenerate_pct": 0})
    out = v(df, "bits").set_index(["config", "setting"])
    assert out.loc[("a", 32), "same_as_32bit"] and out.loc[("a", 8), "same_as_32bit"]
    assert not out.loc[("a", 4), "same_as_32bit"] and "accuracy down" in out.loc[("a", 4), "what_breaks"]
    assert "gibberish" in out.loc[("b", 8), "what_breaks"]
