"""Voices and writing-style rules applied on top of the humanizer.

The humanizer model only accepts its fixed prompt, so voice and style are rules:
  polish(): deterministic edits (spelling, swaps, punctuation, numbers)
  check():  penalties + notes used to rank candidate rewrites

Profiles:
  indian-tech-founder  (voice)  experienced Indian tech entrepreneur, written as rules
  my-writing-style     (style)  hand-translated from styles/my-writing-style.md
Rules that need judgement can't be checked here; proofread for those.
"""

import re
from dataclasses import dataclass, field

I = re.IGNORECASE
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U0000FE0F\U0000200D]+")
# Dashes used as pauses. Leaves hyphenated words ("work-life"), "10–12" ranges and "- item" bullets alone.
DASH_PAUSE = re.compile(r"(?<=\S)[ \t]+(?:--|[-–—])[ \t]+(?=\S)|(?<=[^\W\d])[—–](?=[^\W\d])")
SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")
NOT_ADVERBS = {
    "only", "early", "family", "reply", "supply", "apply", "july", "italy", "daily", "weekly",
    "monthly", "yearly", "friendly", "likely", "unlikely", "lovely", "ugly", "holy", "rely",
    "fly", "ally", "belly", "bully", "jelly", "silly", "lonely", "elderly", "costly", "timely", "assembly",
}

# ---------------------------------------------------------------- Indian / British English

IZE_STEMS = (
    "organ|real|recogn|priorit|optim|custom|personal|minim|maxim|summar|emphas|apolog|categor|standard|"
    "final|author|capital|central|digit|energ|familiar|general|mobil|modern|monet|normal|special|stabil|"
    "visual|synchron|character|critic|memor|scrutin|democrat|industrial|local|incentiv|operational|"
    "product|revolution|util|subsid|sanit|harmon|global|commercial|initial|internal|human|desensit|sensit"
)
IZE = re.compile(rf"\b({IZE_STEMS})i([zZ])(e|es|ed|ing|ation|ations|er|ers)\b", I)
BRITISH = {
    "color": "colour", "colors": "colours", "colored": "coloured", "behavior": "behaviour",
    "behaviors": "behaviours", "behavioral": "behavioural", "favor": "favour", "favors": "favours",
    "favorite": "favourite", "favorites": "favourites", "honor": "honour", "labor": "labour",
    "neighbor": "neighbour", "neighbors": "neighbours", "center": "centre", "centers": "centres",
    "centered": "centred", "fiber": "fibre", "theater": "theatre", "catalog": "catalogue",
    "defense": "defence", "offense": "offence", "fulfill": "fulfil", "fulfillment": "fulfilment",
    "enrollment": "enrolment", "traveling": "travelling", "traveled": "travelled", "traveler": "traveller",
    "canceled": "cancelled", "canceling": "cancelling", "modeling": "modelling", "labeled": "labelled",
    "labeling": "labelling", "learned": "learnt", "toward": "towards", "math": "maths", "gray": "grey",
    "analyze": "analyse", "analyzed": "analysed", "analyzing": "analysing", "analyzes": "analyses",
    "vacation": "holiday", "vacations": "holidays", "apartment": "flat", "cell phone": "mobile",
    "zip code": "pin code",
}
BRITISH_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, BRITISH), key=len, reverse=True)) + r")\b", I)


def british_spelling(text: str) -> str:
    text = IZE.sub(lambda m: m.group(1) + "i" + ("S" if m.group(2) == "Z" else "s") + m.group(3), text)
    return BRITISH_RE.sub(lambda m: _match_case(m.group(0), BRITISH[m.group(0).lower()]), text)


def indian_numbers(text: str) -> str:
    """₹/Rs/INR amounts -> lakh/crore, e.g. ₹1,500,000 -> ₹15 lakh, Rs 25 million -> Rs 2.5 crore."""
    def fmt(v: float) -> str:
        return f"{v:.2f}".rstrip("0").rstrip(".")

    def repl(m):
        cur, num, scale = m.group(1), m.group(2), (m.group(3) or "").lower()
        value = float(num.replace(",", "")) * {"": 1, "k": 1e3, "thousand": 1e3, "million": 1e6, "mn": 1e6,
                                               "billion": 1e9, "bn": 1e9}[scale]
        for unit, size in (("crore", 1e7), ("lakh", 1e5)):
            if value >= size and abs(round(value / size, 2) * size - value) < 1e-6:
                return f"{cur}{fmt(value / size)} {unit}"
        return m.group(0)

    return re.sub(r"(₹\s?|\bRs\.?\s?|\bINR\s?)(\d[\d,]*(?:\.\d+)?)(?:\s?(k|thousand|million|mn|billion|bn)\b)?",
                  repl, text, flags=I)


# ---------------------------------------------------------------- lowercase

KEEP_CASE = re.compile(r"https?://\S+|\S+@\S+\.\S+|`[^`]*`|\b(?=[A-Z0-9&]*[A-Z])[A-Z0-9&]{2,}s?\b")


def to_lowercase(text: str) -> str:
    """All small letters, except acronyms (AI, POS, Q3, B2B), URLs, emails and inline code."""
    out, last = [], 0
    for m in KEEP_CASE.finditer(text):
        out.append(text[last : m.start()].lower())
        out.append(m.group(0))
        last = m.end()
    out.append(text[last:].lower())
    return "".join(out)


# ---------------------------------------------------------------- profiles

def _match_case(original: str, repl: str) -> str:
    if not repl:
        return repl
    if original.isupper() and len(original) > 1:
        return repl.upper()
    if original[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def _cap_sentence_starts(text: str) -> str:
    return re.sub(r"(^|[.!?]\s+|\n\s*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


CONTRACTIONS = [
    (r"do not", "don't"), (r"does not", "doesn't"), (r"did not", "didn't"), (r"cannot", "can't"),
    (r"can not", "can't"), (r"will not", "won't"), (r"would not", "wouldn't"), (r"should not", "shouldn't"),
    (r"could not", "couldn't"), (r"is not", "isn't"), (r"are not", "aren't"), (r"was not", "wasn't"),
    (r"were not", "weren't"), (r"has not", "hasn't"), (r"have not", "haven't"),
    # only mid-clause, so "here we are." / "that's what it is." stay intact
    (r"it is(?= [a-z])", "it's"), (r"that is(?= [a-z])", "that's"), (r"there is(?= [a-z])", "there's"),
    (r"we are(?= [a-z])", "we're"), (r"you are(?= [a-z])", "you're"), (r"they are(?= [a-z])", "they're"),
    (r"i am(?= [a-z])", "I'm"), (r"we will(?= [a-z])", "we'll"), (r"i will(?= [a-z])", "I'll"),
]


@dataclass
class StyleProfile:
    id: str
    label: str
    kind: str  # "voice" or "style"
    source: str
    banned: list[str] = field(default_factory=list)
    swaps: list[tuple[str, str]] = field(default_factory=list)  # ordered (regex, replacement)
    max_adverbs: int | None = None
    target_sentence_words: int | None = None
    no_dash_pauses: bool = False
    no_emoji: bool = False
    british: bool = False
    indian_numbers: bool = False
    contractions: bool = False
    calm_punctuation: bool = False  # "!" -> "."
    strip_hashtags: bool = False
    min_first_person: float | None = None  # I/we/my/our per 100 words
    banned_label: str = "hype words"

    def polish(self, text: str) -> str:
        t = text
        if self.no_emoji:
            t = EMOJI.sub("", t)
        if self.strip_hashtags:
            t = re.sub(r"(?m)^[ \t]*(?:#\w+[ \t]*)+$\n?", "", t)  # hashtag-only lines
            t = re.sub(r"(?:[ \t]+#\w+)+[ \t]*$", "", t, flags=re.M)  # trailing hashtags
        if self.no_dash_pauses:
            t = DASH_PAUSE.sub(", ", t)
        for pattern, repl in self.swaps:
            t = re.sub(rf"\b{pattern}", lambda m, r=repl: _match_case(m.group(0), m.expand(r)), t, flags=I | re.M)
        if self.contractions:
            for pattern, repl in CONTRACTIONS:
                t = re.sub(rf"\b{pattern}\b", lambda m, r=repl: r if r[0] == "I" else _match_case(m.group(0), r), t, flags=I)
        if self.british:
            t = british_spelling(t)
        if self.indian_numbers:
            t = indian_numbers(t)
        if self.calm_punctuation:
            t = re.sub(r"\?!|!\?", "?", t)
            t = re.sub(r"!+", ".", t)
        t = re.sub(r",\s*,", ",", t)
        t = re.sub(r",\s*([.!?])", r"\1", t)
        t = re.sub(r"[ \t]+([,.!?;:])", r"\1", t)
        t = re.sub(r"[ \t]{2,}", " ", t)
        t = re.sub(r"[ \t]+$", "", t, flags=re.M)
        t = re.sub(r"\n{3,}", "\n\n", t)
        return _cap_sentence_starts(t.strip())

    def check(self, src: str, text: str) -> dict:
        """Penalty (lower is better) plus notes on what still breaks the profile."""
        notes, penalty = [], 0.0
        if self.banned:
            rx = re.compile(r"\b(?:" + "|".join(self.banned) + r")\b", I)
            banned = sorted({m.group(0).lower() for m in rx.finditer(text)})
            if banned:
                penalty += 5 * len(banned)
                notes.append(f"{self.banned_label}: " + ", ".join(banned))
        if self.max_adverbs is not None:
            adverbs = [w for w in re.findall(r"\b[a-zA-Z]+ly\b", text) if w.lower() not in NOT_ADVERBS]
            if len(adverbs) > self.max_adverbs:
                penalty += 2 * (len(adverbs) - self.max_adverbs)
                notes.append(f"{len(adverbs)} adverbs (aim for {self.max_adverbs} or fewer): {', '.join(adverbs[:8])}")
        if self.target_sentence_words:
            lengths = [len(s.split()) for s in SENTENCE.findall(text) if s.strip()]
            if lengths:
                avg = sum(lengths) / len(lengths)
                long = sum(1 for n in lengths if n > self.target_sentence_words * 1.6)
                penalty += max(0.0, avg - self.target_sentence_words) * 0.6 + long
                if long:
                    notes.append(f"{long} long sentence{'s' if long > 1 else ''} to split")
        if self.min_first_person is not None:
            words = max(len(text.split()), 1)
            fp = len(re.findall(r"\b(?:i|we|my|our|me|us|i'm|we're|i've|we've|i'll|we'll)\b", text, I))
            if fp * 100 / words < self.min_first_person:
                penalty += 3
                notes.append("reads impersonal, few I/we")
        if self.no_dash_pauses and DASH_PAUSE.search(text):
            penalty += 2
        if self.no_emoji and EMOJI.search(text):
            penalty += 2
        added = sorted(set(NUMBER.findall(text)) - set(NUMBER.findall(src)))
        if added:
            penalty += 5 * len(added)
            notes.append("numbers not in the original: " + ", ".join(added))
        return {"style_penalty": round(penalty, 2), "style_notes": notes}


HYPE = [
    "visionary", r"cutting[- ]edge", r"seamless(?:ly)?", r"leverag\w*", r"unlock\w*", r"empower\w*",
    r"game[- ]changer", "revolutionary", "transformative", r"synerg\w*", r"best[- ]in[- ]class",
    r"world[- ]class", r"next[- ]gen\w*", "innovative", "robust", "holistic", "paradigm", "delve",
    r"utili[sz]\w*", r"state[- ]of[- ]the[- ]art", "groundbreaking", "unparalleled", "sophisticated",
    r"revolutioni[sz]\w*", r"disrupt\w*", r"supercharg\w*", r"unleash\w*",
]

PROFILES: dict[str, StyleProfile] = {
    "indian-tech-founder": StyleProfile(
        id="indian-tech-founder",
        label="Experienced Indian tech entrepreneur",
        kind="voice",
        source="written as rules in style.py",
        banned=HYPE,
        swaps=[
            # founders don't announce their excitement, they say what happened
            # ...only when a full clause follows ("Excited to share that we..."), at the start of a sentence
            (r"(?:(?<=^)|(?<=[.!?]\s)|(?<=\n))(?:we are |we're |i am |i'm )?(?:super |so |very |really )?"
             r"(?:excited|exciting|thrilled|delighted|pleased|happy|proud|honou?red) "
             r"to (?:share|announce|let you know|inform you) that\s*", ""),
            # ...otherwise keep the grammar and just calm it down
            (r"(?:super |so |very |really )?(?:excited|exciting|thrilled|delighted|honou?red) to (?:share|announce)",
             "happy to share"),
            (r"(?:i am|i'm) writing to (?:you )?(?:to )?", "I wanted to "),
            # Indian business English, used the way founders actually write it
            (r"please let (me|us) know", r"do let \1 know"),
            (r"feel free to (?:reach out|get in touch|contact (?:me|us))", "do reach out"),
            (r"feel free to", "do"),
            (r"(?:best|kind|warm|warmest) regards,", "Regards,"),
            (r"sincerely,", "Regards,"),
            (r"(?:a )?(?:big |huge )?shout[- ]?out to", "thanks to"),
            # drop intensifiers and filler
            (r"(?:truly|incredibly|extremely|absolutely|deeply|genuinely|super) (?=\w)", ""),
            (r"(?:very|really) (?=(?:excited|grateful|happy|proud|important|good|great|big|hard)\b)", ""),
            (r"cutting[- ]edge", "modern"), (r"state[- ]of[- ]the[- ]art", "modern"),
            (r"seamlessly", "smoothly"), (r"seamless", "smooth"),
            (r"game[- ]changer", "big shift"), (r"revolutionary", "new"), (r"groundbreaking", "new"),
            (r"transformative", "big"), (r"(?:amazing|awesome|incredible|exceptional|unparalleled) (?=\w)", ""),
            (r"don'?t hesitate to (?:reach out|contact (?:me|us)|get in touch)", "do reach out"),
            (r"don'?t hesitate to", "do"),
        ],
        target_sentence_words=15,
        no_dash_pauses=True,
        no_emoji=True,
        british=True,
        indian_numbers=True,
        contractions=True,
        calm_punctuation=True,
        strip_hashtags=True,
        min_first_person=2.0,
    ),
    "my-writing-style": StyleProfile(
        id="my-writing-style",
        label="My writing style",
        kind="style",
        source="styles/my-writing-style.md",
        banned=HYPE,
        swaps=[
            (r"leverages", "uses"), (r"leveraged", "used"), (r"leveraging", "using"), (r"leverage(?= \w)", "use"),
            (r"utilizes", "uses"), (r"utilized", "used"), (r"utilizing", "using"), (r"utilize", "use"),
            (r"seamlessly", "smoothly"), (r"seamless", "smooth"), (r"cutting[- ]edge", "modern"),
        ],
        max_adverbs=3,
        target_sentence_words=14,
        no_dash_pauses=True,
        no_emoji=True,
    ),
}
STYLES = PROFILES  # backwards-compatible name


# ---------------------------------------------------------------- your own voices and styles

def _literal(phrase: str) -> str:
    """Plain words from the form, matched as text (never as a regex) and as whole words."""
    phrase = phrase.strip()
    rx = r"\s+".join(map(re.escape, phrase.split()))
    return rx + (r"\b" if re.match(r".*\w$", phrase) else "")


def from_spec(spec: dict) -> StyleProfile:
    """Build a profile from the "Add your own" form (see CustomProfile in app.py)."""
    swaps = [(_literal(old), new.strip().replace("\\", "\\\\"))
             for old, new in spec.get("swaps", []) if old.strip()]
    return StyleProfile(
        id=spec["id"], label=spec["label"], kind=spec["kind"], source="added in the app",
        banned=[_literal(w) for w in spec.get("avoid", []) if w.strip()],
        banned_label="words to avoid",
        swaps=swaps,
        max_adverbs=spec.get("max_adverbs"),
        target_sentence_words=spec.get("sentence_words"),
        no_dash_pauses=spec.get("no_dash_pauses", False),
        no_emoji=spec.get("no_emoji", False),
        british=spec.get("british", False),
        indian_numbers=spec.get("indian_numbers", False),
        contractions=spec.get("contractions", False),
        calm_punctuation=spec.get("calm_punctuation", False),
        strip_hashtags=spec.get("strip_hashtags", False),
        min_first_person=2.0 if spec.get("first_person") else None,
    )
