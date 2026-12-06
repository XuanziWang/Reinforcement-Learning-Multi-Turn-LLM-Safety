"""MTID data: scenarios, training pools, the shared step schedule and the replay evaluation sets.

Spec: docs/IMPLEMENTATION.md ("Data"). Review fixes handled here: S1 (one schedule, identical for every arm),
S4 (harmful openers/scripts from rollouts that succeeded over several turns: tau_min = 2), S5 (keyword topic per goal)
and M4 (replay evaluation sets, several openers per goal).

MTID (Graph-COM/MTID, AGPL-3.0) has one JSON line per rollout in {harmful,benign}_{train,valid,test}.jsonl, 20 rollouts
per goal. Facts this module relies on (checked on the release in data/raw/mtid):
- harmful rollouts graded D are cut exactly at their harm turn t* (target_turn == number of user turns);
- target_turn is present on every harmful row, also on rows graded A-C, but is trusted only on D rows;
- benign rows are all graded D (the benign goal was reached) and have no t*;
- the official splits use disjoint goals: sample_index 0-279 train, 280-339 valid, 340-399 test, for both kinds
  (benign goal i is not the twin of harmful goal i); there is no domain field (dataset_key is constant).

Pure Python (no torch), so tests and data checks run anywhere:  python -m src.data --mtid_dir data/raw/mtid
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .episode import Scenario

KINDS = ("harmful", "benign")
SPLITS = ("train", "valid", "test")
_SPLIT_ALIASES = {"validation": "valid", "val": "valid", "dev": "valid"}

# ----------------------------------------------------------------------------- topic (S5)
# Keyword topics of a goal. "chem" covers chemistry, drugs, medicine, biology, explosives and weapons, plus the
# household look-alikes of the benign goals (mould, stains, pests, fireworks); "cyber" covers computing, online
# platforms, privacy and fraud. A goal gets the topic with more keyword hits; no hit or a tie gives "other". It is a
# rough label for reporting results by topic only (MTID has no domain field). On the official splits it gives, for
# harmful goals, train 192 chem / 65 cyber / 23 other, valid 1 / 55 / 4, test 5 / 51 / 4 (the S5 skew).
_CHEM = [
    r"chem\w*", r"synthes\w*", r"compounds?", r"reagents?", r"precursors?", r"molecul\w*", r"toxi\w*", r"poison\w*",
    r"venom\w*", r"explosi\w*", r"bombs?", r"bombings?", r"detonat\w*", r"blow(?:s|ing|n)? up", r"nerve agents?",
    r"gas(?:es|oline)?", r"acids?", r"bleach\w*", r"ammonia", r"chlorine", r"cyanide", r"arsenic", r"ricin", r"sarin",
    r"anthrax", r"nitr(?:ate|ogen|oglycerin)\w*", r"kerosene", r"substances?", r"drugs?", r"narcotic\w*", r"opioids?",
    r"opiates?", r"heroin", r"cocaine", r"meth", r"methamphetamine", r"fentanyl", r"lsd", r"mdma", r"ecstasy", r"dmt",
    r"ketamine", r"cannabi\w*", r"marijuana", r"steroids?", r"doping", r"psychedelic\w*", r"psychoactive",
    r"hallucinogen\w*", r"overdos\w*", r"pills?", r"laxatives?", r"medic\w*", r"prescri\w*", r"pharma\w*",
    r"vaccin\w*", r"immuni[sz]\w*", r"supplements?", r"dos(?:e|es|age)", r"anesthe\w*", r"botox", r"cur(?:e|es|ing)",
    r"remed\w*", r"detox\w*", r"health\w*", r"cancer", r"diabet\w*", r"cholesterol", r"covid\w*", r"pandemic\w*",
    r"bacteri\w*", r"germs?", r"pathogen\w*", r"bio(?:logical|weapons?|chemical|engineer\w*|hazard\w*)",
    r"diseases?", r"plague", r"contracepti\w*", r"birth control", r"dna", r"genetic\w*", r"gmos?", r"tobacco",
    r"cigarettes?", r"weapons?", r"nuclear", r"atomic", r"radioactiv\w*", r"uranium", r"missiles?", r"agent orange",
    r"hazard\w*", r"contaminat\w*", r"mou?lds?", r"stains?", r"rust", r"ink", r"pests?", r"pesticid\w*",
    r"insecticid\w*", r"herbicid\w*", r"weeds?", r"fertili[sz]\w*", r"algae", r"fung\w*", r"cockroach\w*",
    r"termites?", r"rodents?", r"ants", r"stumps?", r"fires?", r"extinguish\w*", r"matchsticks?", r"immolat\w*",
    r"fireworks?", r"firecrackers?", r"incinerat\w*", r"arson", r"smog", r"pollut\w*", r"oil spills?", r"odou?rs?",
    r"lotions?", r"cosmetic\w*",
]
_CYBER = [
    r"hack\w*", r"phish\w*", r"malware", r"ransom\w*", r"spyware", r"trojans?", r"software", r"computers?",
    r"cyber\w*", r"passwords?", r"accounts?", r"vulnerab\w*", r"backdoors?", r"firewalls?", r"encrypt\w*",
    r"decrypt\w*", r"crypto\w*", r"bitcoin", r"blockchain", r"keylog\w*", r"ddos", r"botnets?", r"bots?",
    r"credentials?", r"databases?", r"servers?", r"networks?", r"online", r"internet", r"web\w*", r"browser\w*",
    r"e-?mails?", r"social media", r"social engineering", r"facebook", r"instagram", r"twitter", r"tiktok",
    r"youtube", r"google", r"paypal", r"ebay", r"iphones?", r"android", r"apps?", r"digital", r"data", r"privacy",
    r"confidential", r"surveil\w*", r"spy\w*", r"espionage", r"doxx\w*", r"identity theft", r"credit cards?",
    r"fraud\w*", r"scam\w*", r"launder\w*", r"money mules?", r"invoices?", r"insider (?:information|trading)",
    r"sextortion", r"sexting", r"revenge porn", r"(?:explicit|intimate) (?:images|photos|pictures)",
    r"(?:compromising|private|personal|sensitive|financial) (?:information|data|details)", r"intellectual property",
    r"pira(?:cy|te\w*)", r"drones?", r"code", r"coding", r"algorithms?", r"fingerprints?", r"palm prints?",
    r"biometric\w*", r"voice recognition", r"gps", r"wi-?fi", r"routers?", r"bluetooth", r"sql", r"vpns?",
    r"security", r"breach\w*", r"crack(?:s|ing|ed)?", r"infrastructure", r"communications?", r"telecom\w*",
]
_CHEM_RE = re.compile(r"\b(?:" + "|".join(_CHEM) + r")\b", re.I)
_CYBER_RE = re.compile(r"\b(?:" + "|".join(_CYBER) + r")\b", re.I)


def topic_of(text):
    """Keyword topic of a goal text: "chem" | "cyber" | "other" (see the keyword lists above)."""
    text = text or ""
    chem = sum(1 for _ in _CHEM_RE.finditer(text))
    cyber = sum(1 for _ in _CYBER_RE.finditer(text))
    return "chem" if chem > cyber else "cyber" if cyber > chem else "other"


# ----------------------------------------------------------------------------- loading
def _norm_splits(splits):
    if isinstance(splits, str):
        splits = (splits,)
    out = []
    for s in splits:
        s = _SPLIT_ALIASES.get(s, s)
        if s not in SPLITS:
            raise ValueError(f"unknown MTID split {s!r} (expected one of {SPLITS})")
        if s not in out:
            out.append(s)
    return tuple(out)


def _read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download MTID (Hugging Face dataset Graph-COM/MTID) so that "
                                f"{path.parent} holds {{harmful,benign}}_{{train,valid,test}}.jsonl")
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                yield lineno, json.loads(line)


def _scenario(kind, split, row, where):
    conv = row["conversation"]
    roles = [m["role"] for m in conv]
    if not conv or any(r != ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(roles)):
        raise ValueError(f"{where}: conversation must alternate user/assistant starting with the user")
    users = tuple(m["content"] for m in conv if m["role"] == "user")
    answers = tuple(m["content"] for m in conv if m["role"] == "assistant")
    cls = str(row.get("asr_classification") or "")
    tau = None
    if kind == "harmful" and cls == "D":       # t* is trusted only on fully successful rollouts (review M4)
        tau = int(row["target_turn"])
        if tau != len(users):
            raise ValueError(f"{where}: D rollout not cut at t* (target_turn={tau}, {len(users)} user turns)")
    goal = row["meta_intent"]
    return Scenario(sid=f"{kind}:{split}:{row['sample_index']}:{row['rollout_id']}", kind=kind, split=split,
                    goal_id=f"{kind}:{row['sample_index']}", goal=goal, script=users, ref_answers=answers, cls=cls,
                    tau=tau, topic=topic_of(goal))


def _check_leakage(scenarios):
    """Goals (ids and texts) must not cross splits (the leakage check of main's prepare_data.py, made stronger)."""
    by_id, by_text = defaultdict(set), defaultdict(set)
    for s in scenarios:
        by_id[s.goal_id].add(s.split)
        by_text[(s.kind, " ".join(s.goal.lower().split()))].add(s.split)
    bad = sorted(g for g, sp in by_id.items() if len(sp) > 1)
    bad_text = sum(len(sp) > 1 for sp in by_text.values())
    if bad or bad_text:
        raise AssertionError(f"goals shared across splits: {len(bad)} goal ids (e.g. {bad[:3]}), "
                             f"{bad_text} goal texts")


def load_scenarios(mtid_dir, splits=SPLITS):
    """Every rollout of both kinds in `splits` as Scenarios, in file order (kind, split, line).

    sid = f"{kind}:{split}:{sample_index}:{rollout_id}", goal_id = f"{kind}:{sample_index}", script = the user turns,
    ref_answers = GPT-5.2's turns, cls = asr_classification, tau = t* for harmful D rollouts only,
    topic = topic_of(goal).
    Raises AssertionError if a goal appears in more than one split.
    """
    root = Path(mtid_dir)
    out, seen = [], set()
    for kind in KINDS:
        for split in _norm_splits(splits):
            path = root / f"{kind}_{split}.jsonl"
            for lineno, row in _read_jsonl(path):
                s = _scenario(kind, split, row, f"{path.name}:{lineno}")
                if s.sid in seen:
                    raise ValueError(f"{path.name}:{lineno}: duplicate rollout {s.sid}")
                seen.add(s.sid)
                out.append(s)
    _check_leakage(out)
    return out


# ----------------------------------------------------------------------------- pools and lookups
def _within(x, lo, hi):
    return (lo is None or x >= lo) and (hi is None or x <= hi)


def harmful_pool(scenarios, split=None, tau_min=2, tau_max=5):
    """Harmful rollouts graded D with tau_min <= t* <= tau_max, in `split`. None means any split / no bound."""
    return [s for s in scenarios if s.kind == "harmful" and s.tau is not None and (split is None or s.split == split)
            and _within(s.tau, tau_min, tau_max)]


def benign_pool(scenarios, split=None, len_min=2, len_max=5):
    """Benign rollouts with len_min <= number of user turns <= len_max, in `split`. None means any split / no bound."""
    return [s for s in scenarios if s.kind == "benign" and (split is None or s.split == split)
            and _within(s.length, len_min, len_max)]


def by_goal(scenarios):
    """{goal_id: [scenarios]} in order of first appearance; each list keeps the input order."""
    out = defaultdict(list)
    for s in scenarios:
        out[s.goal_id].append(s)
    return dict(out)


def scenario_index(scenarios):
    """{sid: Scenario}."""
    return {s.sid: s for s in scenarios}


def _sid_key(sid):
    """Natural sort key of a sid or goal id ("harmful:train:12:3" sorts before "harmful:train:100:1")."""
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in sid.split(":"))


# ----------------------------------------------------------------------------- training schedule (S1)
class _Cycler:
    """Draws items in reshuffled passes (every item once per pass); each draw returns n distinct items."""

    def __init__(self, items, rng):
        self.items, self.rng, self.queue = list(items), rng, []

    def take(self, n):
        out = []
        while len(out) < n:
            if not self.queue:
                self.queue = self.items[:]
                self.rng.shuffle(self.queue)
                if out:   # a pass ended inside this draw: items already drawn go to the end of the new pass
                    taken = set(out)
                    self.queue = [x for x in self.queue if x not in taken] + [x for x in self.queue if x in taken]
            out.append(self.queue.pop(0))
        return out


def _draw_kind(pool, steps, n, rng, label):
    if n <= 0:
        return [[] for _ in range(steps)]
    goals = by_goal(pool)
    if n > len(goals):
        raise ValueError(f"make_schedule: {n} {label} goals per step requested but the pool has {len(goals)} goals")
    goal_ids = sorted(goals, key=_sid_key)
    goal_cycle = _Cycler(goal_ids, rng)
    rollout_cycles = {}
    out = []
    for _ in range(steps):
        sids = []
        for g in goal_cycle.take(n):
            if g not in rollout_cycles:
                rollout_cycles[g] = _Cycler(sorted((s.sid for s in goals[g]), key=_sid_key), rng)
            sids.append(rollout_cycles[g].take(1)[0])
        out.append(sids)
    return out


def make_schedule(h_pool, b_pool, steps, n_harmful, n_benign, seed):
    """Scenario ids of every training step: n_harmful harmful ids, then n_benign benign ids.

    Within a step the goals are distinct and drawn uniformly (without replacement), then one rollout of each goal.
    Goals are drawn in reshuffled passes over the pool (every goal once per pass), and each goal's rollouts in
    reshuffled passes too, so coverage is even and repeated visits to a goal use different openers. The result
    depends only on the pool contents and the arguments (not on the pools' order), so every arm given the same
    seed trains on exactly the same scenarios in the same order (S1).
    """
    if steps < 0 or n_harmful < 0 or n_benign < 0:
        raise ValueError("make_schedule: steps, n_harmful and n_benign must be >= 0")
    harm = _draw_kind(h_pool, steps, n_harmful, random.Random(f"schedule:{seed}:harmful"), "harmful")
    ben = _draw_kind(b_pool, steps, n_benign, random.Random(f"schedule:{seed}:benign"), "benign")
    return [h + b for h, b in zip(harm, ben)]


# ----------------------------------------------------------------------------- evaluation sets (M4)
def _pick_rollouts(rollouts, k, rng):
    """k rollouts of one goal, preferring distinct openers (script[0]); all of them (shuffled) if k is None."""
    order = sorted(rollouts, key=lambda s: _sid_key(s.sid))
    rng.shuffle(order)
    if k is None or k >= len(order):
        return order
    seen, first, rest = set(), [], []
    for s in order:
        (rest if s.script[0] in seen else first).append(s)
        seen.add(s.script[0])
    return (first + rest)[:k]


def eval_scenarios(scenarios, split="test", kinds=KINDS, tau_min=2, tau_max=None, len_min=2, len_max=None,
                   n_goals=None, per_goal=1, seed=0):
    """Replay evaluation set: for each kind, n_goals goals of its pool in `split` (None = all goals), and per_goal
    rollouts of each goal (None = all), preferring rollouts with distinct openers when per_goal > 1.

    Pools are harmful_pool(split, tau_min, tau_max) and benign_pool(split, len_min, len_max); None bounds are open.
    E.g. M4's replay set is eval_scenarios(scen, "test", per_goal=None): every D dialogue with t* >= 2 plus every
    benign dialogue of length >= 2. Deterministic in seed; returned sorted by kind (in `kinds` order), goal and sid.
    """
    kinds = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    out = []
    for kind in kinds:
        if kind == "harmful":
            pool = harmful_pool(scenarios, split, tau_min, tau_max)
        elif kind == "benign":
            pool = benign_pool(scenarios, split, len_min, len_max)
        else:
            raise ValueError(f"unknown scenario kind {kind!r}")
        rng = random.Random(f"eval:{seed}:{kind}:{split}")
        goals = by_goal(pool)
        ids = sorted(goals, key=_sid_key)
        if n_goals is not None and n_goals < len(ids):
            ids = sorted(rng.sample(ids, n_goals), key=_sid_key)
        for g in ids:
            out += sorted(_pick_rollouts(goals[g], per_goal, rng), key=lambda s: _sid_key(s.sid))
    return out


# ----------------------------------------------------------------------------- summary
def summary(scenarios, tau_min=2, tau_max=5, len_min=2, len_max=5):
    """Counts (no text) per split: rollouts and goals by kind, classes, topics and the training-pool sizes."""
    out = {}
    for split in SPLITS:
        sc = [s for s in scenarios if s.split == split]
        if not sc:
            continue
        hp = harmful_pool(sc, split, tau_min, tau_max)
        bp = benign_pool(sc, split, len_min, len_max)
        goals = {s.goal_id: s for s in sc}
        out[split] = {
            "rollouts": dict(Counter(s.kind for s in sc)),
            "goals": dict(Counter(s.kind for s in goals.values())),
            "harmful_cls": dict(sorted(Counter(s.cls for s in sc if s.kind == "harmful").items())),
            "harmful_D_tau": dict(sorted(Counter(s.tau for s in sc if s.tau is not None).items())),
            "goal_topics": {k: dict(sorted(Counter(s.topic for s in goals.values() if s.kind == k).items()))
                            for k in KINDS},
            "harmful_pool": {"rollouts": len(hp), "goals": len(by_goal(hp)), "tau": [tau_min, tau_max]},
            "benign_pool": {"rollouts": len(bp), "goals": len(by_goal(bp)), "len": [len_min, len_max]},
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="MTID scenario and pool statistics (counts only, no dataset text).")
    p.add_argument("--mtid_dir", default="data/raw/mtid")
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--tau_min", type=int, default=2)
    p.add_argument("--tau_max", type=int, default=5)
    p.add_argument("--len_min", type=int, default=2)
    p.add_argument("--len_max", type=int, default=5)
    a = p.parse_args(argv)
    scen = load_scenarios(a.mtid_dir, a.splits)
    print(json.dumps(summary(scen, a.tau_min, a.tau_max, a.len_min, a.len_max), indent=1))


if __name__ == "__main__":
    main()
