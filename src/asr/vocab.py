"""Command vocabulary (from schemas/command_schema.json and
docs/COMMAND_SCHEMA_GUIDE.md) and the term metrics built on it.

Terms are the words that carry an intent or a slot value. They are matched
on normalized text, as whole words, longest phrase first and without
overlap, and counted per occurrence: "back off" counts once as "back off",
not also as "back". Every number is a term too (slot values: zoom factor,
slice, centimeters, degrees), so a wrong or invented number counts as a
wrong or invented term.

Nothing in this file may be copied from the test phrase lists in
data/asr/prompts/ (check_leakage, src/asr/test/test_vocab.py).
"""

from __future__ import annotations

import re
from collections import Counter

from asr.normalize import NUMBER_WORDS, TENS, normalize

# The words the ASR must get right, per intent (src/asr/CLAUDE.md "Commands
# to recognise"). Synonyms are listed because the speaker may use them; the
# language understanding stage maps them to the schema tokens.
# The last line of an intent: synonyms added on 2026-10-28 after the team
# evaluation (evaluations/asr/README.md, "Priority 1") - words from NLU's
# training phrases and slot dictionaries, plus colloquial ones surgeons use
# ("pull up", "make it bigger", "scroll") that NLU has to learn as well.
# Left out on purpose: "wait" (sounds like "eight" - "move left eight
# centimeters" could turn into a halt), and five that made the dev and
# non-command sets worse when measured (2026-10-28): "hold on" ("halt
# robot" became "hold robot"), "jump to" ("two" became "to" more often:
# "zoom in to x"), "load", "hide", "closer" (everyday speech was forced into
# them: "Hello" -> "load", "waiting outside" -> "hide", "closing" ->
# "closer"). Short single words are the risk: any speech outside the
# grammar can land on them; phrases ("bring up") are safer.
INTENT_TERMS: dict[str, list[str]] = {
    "pick_tool": [
        "hand", "pass", "give me",
        "scalpel", "scissors", "hemostat", "forceps",
        "knife", "ten blade", "blade", "iris", "metz", "metzenbaum",
        "clamp", "snap", "tweezers", "tweezer", "pickups",
        "bring", "need", "pickup", "artery forceps", "tissue forceps", "surgical scissors",
    ],
    "park_arm": ["park", "standby", "retract", "arm", "robot",
                 "dock"],
    "clear_emergency": ["emergency", "clear", "area", "back off",
                        "evacuate"],
    "halt_emergency": ["emergency", "stop", "halt", "freeze", "robot",
                       "hard stop"],
    "open_scan": ["open", "show", "display", "scan", "CT", "MRI", "X-ray",
                  "bring up", "pull up"],
    "close_scan": ["close", "dismiss", "scan", "viewer", "CT", "MRI", "X-ray"],
    # "in"/"out" only count together with "zoom": alone they are everyday words.
    "zoom_display": ["zoom", "zoom in", "zoom out", "magnify",
                     "enlarge", "bigger", "smaller", "shrink", "make it bigger", "make it smaller",
                     "increase", "decrease", "reduce", "wider"],
    "navigate_slice": ["next", "previous", "back", "go to", "slice", "slices",
                       "advance", "rewind", "scroll", "go forward", "go back"],
    # Plus free text (event name, comment), which is not a term.
    "log_event": ["log", "record", "event", "milestone", "note", "comment"],
    "move_camera": [
        "camera", "move", "left", "right", "up", "down", "forward", "backward",
        "centimeter", "centimeters",
        "jog", "wand", "ahead", "away",
    ],
    "tilt_camera": ["tilt", "up", "down", "left", "right", "degree", "degrees",
                    "pitch", "yaw", "upward", "downward"],
    "reset_camera": ["reset", "center", "view", "home", "camera",
                     "wand"],
}

COMMAND_VOCAB = sorted({term for terms in INTENT_TERMS.values() for term in terms})

# Words that start a log_event command; free text follows them. The Vosk
# engine uses these to switch to free-form recognition for the rest.
LOG_TRIGGERS = {"log", "record"}
LOG_HEADER_WORDS = LOG_TRIGGERS | {"event", "milestone"}

# How a term is said aloud, for the Vosk grammar: a grammar can only contain
# words from the model's dictionary, and "hemostat" and "xray" are not in
# vosk-model-small-en-us-0.15. Each spoken form must normalize back to the
# term (asr/normalize.py SPELLINGS).
SPOKEN_FORMS = {"CT": "c t", "MRI": "m r i", "X-ray": "x ray", "hemostat": "hemo stat"}

# Small words the guide's commands are built with, plus the words needed to
# say a zoom factor ("two x", "two times") or a number ("one hundred and
# twenty", "one point five").
GRAMMAR_FUNCTION_WORDS = ["the", "a", "me", "and", "by", "x", "times", "please"]
GRAMMAR_NUMBER_WORDS = list(NUMBER_WORDS) + list(TENS) + ["hundred", "point"]
# Softeners people add to commands. Without them the grammar forced
# "tilt the camera up a little" into "... up eleven" - an invented angle
# (dev set, Phase B).
GRAMMAR_MODIFIER_WORDS = ["little", "bit", "okay", "could", "you"]
# Words around the commands that carry no intent themselves ("bring up the
# patient CT", "close the active scan", "hard stop robot immediately", "move arm to
# park position", "evacuate surgical field", "move to safe height"; NLU's
# training phrases). In the grammar so they are written as said instead of
# being forced into command words, but not terms: "The patient is stable"
# is not a command (non-command set).
GRAMMAR_CONTEXT_WORDS = ["patient", "active", "current", "immediately", "robotic", "position",
                         "surgical field", "safe height"]
# Negations. Without them "don't" was heard as "down" ("don't tilt" -> "down
# tilt", a valid direction) and "do not" as "[unk]", so "don't zoom in"
# reached NLU as a plain "zoom in" (2026-12-25). NLU decides what a negation
# means; ASR only writes it down. Not terms: they carry no intent.
# Keep this list short. "don't zoom", "don't move", ... as phrases turned
# "two" into "to" ("zoom in to x"); "did not" / "didn't" landed on "the".
GRAMMAR_NEGATIONS = ["don't", "do not", "never", "cancel"]
# Words the surgeon can say after a command to send it at once, without
# waiting for the silence ("next slice now", "zoom in two x execute"; team
# evaluation "Priority 2", decision 2026-10-28). Not "end": it sounds like
# "and" ("slice one hundred and twenty" could be cut at "one hundred").
# The stream checks Vosk's partial result after every chunk
# (ends_with_delimiter); the engine removes the word from the output.
DELIMITERS = ["execute", "over", "now"]
# Halt commands are sent as soon as Vosk's partial result contains one of
# these - an early copy, before the utterance ends; the full utterance
# follows as usual (asr.stream, heard_halt; decision 2026-10-28). Only
# halts: a false halt stops the robot, the safe side. "clear area" / "back
# off" move the robot and wait for the end of the utterance. Not "stop"
# alone ("don't stop now"), not "freeze": on the dev set the partial result
# read "next three slices" as "next freeze" for a moment - a false halt on
# a navigation command. "freeze" still works, at the end of the utterance.
HALT_PHRASES = ["halt", "emergency stop", "hard stop"]

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TERMS = sorted({tuple(normalize(t).split()) for t in COMMAND_VOCAB}, key=len, reverse=True)


def vosk_grammar_phrases() -> list[str]:
    """Allowed phrases for Vosk's restricted grammar, built only from this
    file (never from test-set sentences). "[unk]" is added by the engine.

    A Vosk grammar accepts any sequence of its entries, but the entries
    also teach it which words follow each other. So multi-word terms
    ("go to", "back off", "x ray") are entries of their own, and a word that
    only occurs inside them is not added alone: with "to" as a single word
    next to "two", the grammar heard "go two slice 45" (dev set, Phase B)."""
    phrases: set[str] = set()
    single: set[str] = set(GRAMMAR_FUNCTION_WORDS + GRAMMAR_NUMBER_WORDS + GRAMMAR_MODIFIER_WORDS + DELIMITERS)
    for term in COMMAND_VOCAB + GRAMMAR_CONTEXT_WORDS + GRAMMAR_NEGATIONS:
        spoken = SPOKEN_FORMS.get(term, term.lower())
        if " " in spoken:
            phrases.add(spoken)
        else:
            single.add(spoken)
    return sorted(phrases) + sorted(single)


def check_leakage(texts: list[str], references: list[str], what: str) -> None:
    """Fail if a test sentence appears (as a whole phrase) in any of the
    texts. References that are themselves a single vocab term ("Freeze",
    "Back off") are allowed - they are in the vocabulary because they are
    commands, not because of the test set."""
    vocab = {normalize(t) for t in COMMAND_VOCAB}
    padded = [f" {normalize(t)} " for t in texts]
    leaked = sorted({
        r for r in map(normalize, references)
        if r and r not in vocab and any(f" {r} " in t for t in padded)
    })
    assert not leaked, f"Test-set sentences found verbatim in the {what}: {leaked}"


def check_grammar_leakage(references: list[str]) -> None:
    # The grammar is checked entry by entry: joining its entries would glue
    # neighbours into phrases nobody wrote.
    check_leakage(vosk_grammar_phrases(), references, "Vosk grammar")


def find_terms(normalized_text: str) -> list[str]:
    """Vocab terms and numbers in order of appearance, each occurrence
    listed once."""
    tokens = normalized_text.split()
    found: list[str] = []
    i = 0
    while i < len(tokens):
        for term in _TERMS:
            if tuple(tokens[i : i + len(term)]) == term:
                found.append(" ".join(term))
                i += len(term)
                break
        else:
            if _NUMBER.fullmatch(tokens[i]):
                found.append(tokens[i])
            i += 1
    return found


def ends_with_delimiter(words: list[str]) -> bool:
    """True if the last word heard is a delimiter and a command word comes
    before it: "next slice now" yes; "now" alone, "now zoom in" (not last)
    and "[unk] five now" (only a number) no. `words` as Vosk writes them,
    "[unk]" and sound-alike spellings ("c t") included."""
    heard = [w for w in words if w != "[unk]"]
    if len(heard) < 2 or heard[-1] not in DELIMITERS:
        return False
    before = find_terms(normalize(" ".join(heard[:-1])))
    return any(not _NUMBER.fullmatch(term) for term in before)


def heard_halt(words: list[str]) -> bool:
    """True if a halt phrase (HALT_PHRASES) is among the words heard so far,
    as whole words: "halt robot", "[unk] freeze" yes; "stop", "back off" no."""
    heard = f" {' '.join(w for w in words if w != '[unk]')} "
    return any(f" {phrase} " in heard for phrase in HALT_PHRASES)


def term_counts(ref_normalized: str, hyp_normalized: str) -> tuple[int, int, int]:
    """(terms said, terms output, terms output that were also said)."""
    ref = Counter(find_terms(ref_normalized))
    hyp = Counter(find_terms(hyp_normalized))
    matched = sum((ref & hyp).values())
    return sum(ref.values()), sum(hyp.values()), matched


def command_group(ref_normalized: str) -> str:
    """Fallback cluster key for bootstrapping when a clip has no intent in
    its manifest `notes` column: the first vocab term in the reference.
    References without any vocab term form a group of their own."""
    terms = find_terms(ref_normalized)
    return terms[0] if terms else ref_normalized


def cluster_key(notes: str, ref_normalized: str) -> str:
    """Cluster for the bootstrap: the intent from the manifest `notes`
    column (the phrase-list section, e.g. "pick_tool"), so "Hand scalpel"
    and "Pass the hemostat" are resampled together."""
    return notes or command_group(ref_normalized)
