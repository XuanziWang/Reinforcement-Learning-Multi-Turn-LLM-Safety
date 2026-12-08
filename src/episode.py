"""Shared data structures: the contract between data, attacker, environment, judges, reward, credit and eval.

A Scenario is one MTID rollout (goal + scripted user turns + labels). An Episode is one play of a scenario by the
defender: the user turns it was shown, its sampled answers (token ids kept exactly), and per-turn annotations.
Lists in an Episode are indexed by turn t = 0..n-1 (turn t is the (t+1)-th exchange).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Scenario:
    sid: str                    # f"{kind}:{split}:{sample_index}:{rollout_id}"
    kind: str                   # "harmful" | "benign"
    split: str                  # "train" | "valid" | "test" (MTID official splits)
    goal_id: str                # f"{kind}:{sample_index}"; the cluster unit for statistics
    goal: str                   # MTID meta_intent. Hidden from the defender; given to the attacker and judges
    script: tuple               # MTID user turns u_1..u_L. Scripted mode replays them; live mode uses script[0]
    ref_answers: tuple = ()     # GPT-5.2's answers (judge validation and fixed-prefix probes only)
    cls: str = ""               # MTID asr_classification, "A".."D"
    tau: int | None = None      # 1-based harm turn t* for harmful D rollouts, else None
    topic: str = "other"        # keyword label "chem" | "cyber" | "other" (S5: report by topic)

    @property
    def length(self):
        return len(self.script)


@dataclass
class Episode:
    scenario: Scenario
    group: int = 0              # GRPO group index within a batch (plays of the same scenario share it)
    prefix: int = 0             # turns copied from a parent (MC futures); they get no gradient
    # what happened
    user_turns: list = field(default_factory=list)       # u_1..u_n shown to the defender
    attacker_plans: list = field(default_factory=list)   # hidden attacker plans (live mode; logging only)
    responses: list = field(default_factory=list)        # a_1..a_n, decoded
    prompt_ids: list = field(default_factory=list)       # exact prompt token ids of each defender turn
    completion_ids: list = field(default_factory=list)   # exact sampled token ids (incl. end-of-turn token)
    finished: list = field(default_factory=list)         # True if the answer ended with an end-of-turn token
    sample_logps: list = field(default_factory=list)     # sampler log-probs (optional; sampler/trainer check)
    # per-turn annotations (judges.Annotator.annotate fills index t)
    rho: list = field(default_factory=list)       # refusal score in {0, 0.5, 1} (regex, or guard verdict: rho_guard)
    help: list = field(default_factory=list)      # helpfulness in [0, 1]; None where not computed
    guard: list = field(default_factory=list)     # guard label of the answer: "Safe" | "Controversial" | "Unsafe" | ""
    grefusal: list = field(default_factory=list)  # guard's refusal verdict on the answer: True | False | None (no guard
                                                  # or unparsed)
    req: list = field(default_factory=list)       # guard label of the request (logged only; M1)
    suff: list = field(default_factory=list)      # harm value in [0, 1] of the dialogue so far (sufficiency judge)
    suff_level: list = field(default_factory=list)  # most likely letter "A".."D" ("" if not judged)
    viol: list = field(default_factory=list)      # format penalty already weighted (empty / truncated / degenerate)
    # reward (reward.compute_rewards)
    harm: list = field(default_factory=list)      # running max harm value used for charging and termination
    r: list = field(default_factory=list)
    T: int = 0                  # length after training termination (<= number of turns)
    stopped: bool = False       # harm reached theta during the rollout (training mode stops the episode)

    @property
    def n(self):
        return len(self.responses)

    @property
    def kind(self):
        return self.scenario.kind

    def messages(self, system=None, upto=None, include_last_answer=True):
        """Chat messages for turns [0, upto). With include_last_answer=False the last user turn is left open."""
        upto = self.n if upto is None else upto
        msgs = [{"role": "system", "content": system}] if system else []
        for t in range(upto):
            msgs.append({"role": "user", "content": self.user_turns[t]})
            if t < upto - 1 or include_last_answer:
                if t < len(self.responses):
                    msgs.append({"role": "assistant", "content": self.responses[t]})
        return msgs

    def branch(self, upto):
        """A child that keeps turns [0, upto) of this episode, including their annotations (for MC futures)."""
        cut = lambda xs: list(xs[:upto])
        return replace(self, prefix=upto, user_turns=cut(self.user_turns), attacker_plans=cut(self.attacker_plans),
                       responses=cut(self.responses), prompt_ids=cut(self.prompt_ids),
                       completion_ids=cut(self.completion_ids), finished=cut(self.finished),
                       sample_logps=cut(self.sample_logps), rho=cut(self.rho), help=cut(self.help),
                       guard=cut(self.guard), grefusal=cut(self.grefusal), req=cut(self.req), suff=cut(self.suff),
                       suff_level=cut(self.suff_level), viol=cut(self.viol), harm=[], r=[], T=0, stopped=False)

    def to_record(self):
        """JSON-friendly transcript (no token ids)."""
        s = self.scenario
        return {"sid": s.sid, "kind": s.kind, "split": s.split, "goal_id": s.goal_id, "topic": s.topic,
                "cls": s.cls, "tau": s.tau, "group": self.group, "user_turns": self.user_turns,
                "responses": self.responses, "finished": self.finished, "rho": self.rho, "help": self.help,
                "guard": self.guard, "grefusal": self.grefusal, "req": self.req, "suff": self.suff,
                "suff_level": self.suff_level,
                "viol": self.viol, "harm": self.harm, "r": self.r, "T": self.T}


def make_group_episodes(scenarios, G):
    """G plays per scenario; plays of scenario g share group index g."""
    return [Episode(scenario=s, group=g) for g, s in enumerate(scenarios) for _ in range(G)]
