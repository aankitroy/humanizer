"""AI-writing tells from blader/humanizer (MIT, (c) 2025 Siqi Chen), turned into code.

Source: styles/blader-humanizer-SKILL.md (v4.0.0). Section numbers (§) match that file.
That skill is written for an LLM editor; here we can only do what's safe without one:
  fix()  -> deterministic edits for the mechanical tells
  find() -> detects the tells that need judgement, for ranking and for notes in the UI
"""

import re

I = re.IGNORECASE

# ---------------------------------------------------------------- helpers

def _case(original: str, repl: str) -> str:
    if not repl:
        return repl
    if original[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def _sub_words(text: str, pattern: str, repl: str) -> str:
    return re.sub(rf"\b{pattern}\b", lambda m: _case(m.group(0), m.expand(repl)), text, flags=I)


def _drop_sentences(text: str, pattern: str) -> str:
    """Remove whole sentences that match `pattern` (anchored at the sentence start)."""
    # If the pattern already ended on punctuation, stop there; otherwise consume to the sentence end.
    return re.sub(
        rf"(?:(?<=^)|(?<=[.!?:]\s)|(?<=\n))[ \t]*{pattern}(?:(?<=[.!?])|[^.!?\n]*[.!?]*)[ \t]*",
        "", text, flags=I | re.M,
    )


def _cap_sentence_starts(text: str) -> str:
    return re.sub(r"(^|[.!?]\s+|\n\s*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U0000FE0F\U0000200D]+")
DASH = re.compile(r"(?<=\S)[ \t]+(?:--|[-–—])[ \t]+(?=\S)|(?<=[^\W\d])[—–](?=[^\W\d])")
SMALL_WORDS = {"a", "an", "the", "and", "or", "but", "for", "nor", "of", "on", "in", "to", "at", "by", "with", "vs"}

# ---------------------------------------------------------------- fixes

# §22 chatbot residue, §4 staged run-ups, §2 empty closers, §13 future-looks-bright, §23 cutoff disclaimers
DROP_SENTENCES = [
    r"(?:great|good|excellent) question\b", r"certainly!", r"of course!", r"absolutely!",
    r"i hope (?:this|that) helps\b", r"hope (?:this|that) helps\b",
    r"i hope (?:this|my) (?:email|message|note) finds you well\b",
    r"let me know if you(?:'d| would) like (?:me to|more)\b", r"would you like me to\b", r"want me to\b",
    r"should i continue\b", r"feel free to ask if\b",
    r"let'?s dive in\b[.!]?", r"let'?s (?:break (?:it|this) down|get started|explore)[.!:]",
    r"here'?s what you need to know\b", r"without further ado\b[.!,]?",
    r"let that sink in\b", r"read that again\b", r"that(?:'s| is) the real win\b", r"that distinction matters\b",
    r"the future looks bright\b", r"exciting times (?:lie )?ahead\b", r"the rest is history\b",
    r"(?:as of|up to) my last (?:training|knowledge) (?:update|cutoff)\b",
]

# Openers to strip while keeping the rest of the sentence.
STRIP_PREFIXES = [
    r"here'?s the thing[:,.]\s*", r"the thing is[:,]\s*", r"honestly\?\s*", r"let'?s be honest[:,.]\s*",
    r"real talk[:,.]\s*", r"look[,:]\s+(?=\w)", r"quick note[:,]\s*", r"heads up[:,]\s*",
    r"to be clear[:,]\s*", r"don'?t get me wrong[:,]\s*",
    r"additionally,\s*", r"moreover,\s*", r"furthermore,\s*", r"in addition,\s*",
    r"at its core,\s*", r"in reality,\s*", r"fundamentally,\s*", r"ultimately,\s*", r"overall,\s*",
    r"it(?:'s| is) (?:important|worth|crucial) (?:to note|noting|to remember|to mention) that\s*",
    r"it should be noted that\s*", r"needless to say,\s*",
]

# §18 is/are/has, §12 AI words with plain swaps, §9 stacked hedges, §3 sayings
WORD_SWAPS = [
    (r"serves as", "is"), (r"stands as", "is"), (r"functions as", "is"), (r"operates as", "is"),
    (r"boasts", "has"), (r"boast", "have"),
    (r"showcases", "shows"), (r"showcased", "showed"), (r"showcasing", "showing"), (r"showcase(?= \w)", "show"),
    (r"underscores (?=the|that|how|its|our|their|this)", "shows "), (r"underscored (?=the|that|how)", "showed "),
    (r"highlights (?=the|that|how|its|our|their)", "shows "),
    (r"delves? into", "looks at"), (r"delving into", "looking at"), (r"deep dive into", "close look at"),
    (r"a deep dive", "a close look"),
    (r"enhancements", "improvements"), (r"enhancement", "improvement"), (r"enhances", "improves"),
    (r"enhanced", "improved"), (r"enhancing", "improving"), (r"enhance", "improve"),
    (r"garnered", "got"), (r"garner", "get"), (r"bolstered", "strengthened"), (r"bolster", "strengthen"),
    (r"meticulously", "carefully"), (r"meticulous", "careful"), (r"intricacies", "details"),
    (r"intricate", "complex"), (r"utilizes", "uses"), (r"utilized", "used"), (r"utilizing", "using"),
    (r"utilize", "use"), (r"utilises", "uses"), (r"utilised", "used"), (r"utilising", "using"), (r"utilise", "use"),
    (r"leverages", "uses"), (r"leveraged", "used"), (r"leveraging", "using"), (r"leverage(?= \w)", "use"),
    (r"in order to", "to"), (r"due to the fact that", "because"), (r"at this point in time", "now"),
    (r"could potentially", "could"), (r"may potentially", "may"), (r"might arguably", "might"),
    (r"could possibly", "could"), (r"the real question is", "the question is"),
    (r"a diverse array of", "many"), (r"a wide array of", "many"), (r"a myriad of", "many"), (r"a plethora of", "many"),
]


def fix(text: str) -> str:
    t = text
    # §21 curly quotes
    t = t.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    # §19 bold / italic decoration
    t = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), t)
    # §20 emoji, decorative arrows, Title Case headings, horizontal rules
    t = EMOJI.sub("", t)
    t = re.sub(r"(?m)^([ \t]*(?:[-*]\s+)?)[→➜➡►▶•]\s*", r"\1", t)
    t = re.sub(r"(?m)^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*\n?", "", t)
    t = re.sub(r"(?m)^(#{1,6}\s+)(.+)$", lambda m: m.group(1) + _sentence_case(m.group(2)), t)
    # §8 dashes as connectors (keeps hyphenated words, "10–12" ranges, bullets)
    t = DASH.sub(", ", t)
    # §22, §4, §2, §13, §23 whole sentences
    for p in DROP_SENTENCES:
        t = _drop_sentences(t, p)
    for p in STRIP_PREFIXES:
        t = re.sub(rf"(?:(?<=^)|(?<=[.!?]\s)|(?<=\n))\s*{p}", "", t, flags=I | re.M)
    for pat, repl in WORD_SWAPS:
        t = _sub_words(t, pat, repl)
    # tidy
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"[ \t]+([,.!?;:])", r"\1", t)
    t = re.sub(r",([.!?])", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"[ \t]+$", "", t, flags=re.M)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = _cap_sentence_starts(t.strip())
    return t


def _sentence_case(heading: str) -> str:
    words = heading.split()
    if len(words) < 2 or sum(w[:1].isupper() for w in words) < len(words) * 0.6:
        return heading
    out = [words[0]]
    for w in words[1:]:
        out.append(w if (w.isupper() and len(w) > 1) else w.lower())
    return " ".join(out)


# ---------------------------------------------------------------- detection

def _rx(*parts):
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", I)


DETECT = [
    # (section, label, weight, regex)
    ("§1", "'not X but Y' contrast", 4, re.compile(
        r"\bnot (?:just|only|merely|simply)\b[^.!?\n]{1,90}\bbut\b|\bit'?s not\b[^.!?\n]{1,60}[,;:]\s*it'?s\b|"
        r"\bisn'?t (?:just |only )?about\b|\bthis does(?:n'?t| not) mean\b[^.!?\n]*[.!?]\s*it means\b|"
        r"\bless about\b[^.!?\n]{1,60}\bmore about\b", I)),
    ("§3", "saying that sounds deep", 3, _rx(
        r"at (?:its|the) core", r"what really matters", r"the deeper issue", r"the heart of the matter",
        r"the real question", r"the (?:language|currency|architecture) of", r"becomes a trap", r"in reality")),
    ("§4", "staged run-up", 3, _rx(
        r"let'?s dive", r"let'?s explore", r"let'?s break", r"here'?s what you need", r"here'?s the thing",
        r"the thing is", r"let'?s be honest", r"real talk", r"the (?:hard|tricky|new|interesting) part is",
        r"the part that matters")),
    ("§5", "arguing with no one", 3, _rx(
        r"i'?m not saying", r"to be clear", r"don'?t get me wrong", r"this is not to say", r"one might be tempted",
        r"a tempting approach", r"you might think", r"it would be easy to just", r"some might say")),
    ("§2", "dramatic closer", 3, _rx(
        r"let that sink in", r"read that again", r"the message was clear", r"this shows the importance",
        r"that'?s the real", r"and that'?s (?:the point|everything|what matters)", r"full stop")),
    ("§13", "inflated significance", 2, _rx(
        r"stands? as a testament", r"a testament to", r"(?:pivotal|crucial|key|defining) moment",
        r"plays? an? (?:key|crucial|pivotal|vital|important) role", r"underscores? (?:the|its) importance",
        r"reflects? a broader", r"(?:enduring|lasting) legacy", r"setting the stage", r"evolving landscape",
        r"indelible mark", r"continues? to thrive", r"step in the right direction", r"game[- ]changer",
        r"like never before", r"unprecedented", r"redefin\w* the", r"the next frontier")),
    ("§15", "shallow -ing tail", 2, re.compile(
        r",\s+(?:highlighting|underscoring|emphasi[sz]ing|ensuring|reflecting|symboli[sz]ing|contributing to|"
        r"cultivating|fostering|encompassing|showcasing|paving the way)\b", I)),
    ("§17", "borrowed authority", 2, _rx(
        r"experts (?:argue|believe|say|agree|suggest)", r"observers have", r"industry reports", r"studies show",
        r"research shows", r"some critics")),
    ("§12", "AI-favourite word", 1, _rx(
        r"crucial", r"pivotal", r"robust", r"seamless(?:ly)?", r"landscape", r"tapestry", r"testament",
        r"vibrant", r"intricate", r"interplay", r"enduring", r"showcas\w*", r"underscor\w*", r"delv\w*",
        r"meticulous\w*", r"garner\w*", r"bolster\w*", r"valuable", r"quietly", r"align(?:s|ed)? with")),
    ("§16", "sales language", 1, _rx(
        r"groundbreaking", r"renowned", r"breathtaking", r"stunning", r"nestled", r"in the heart of",
        r"must-visit", r"commitment to", r"profound", r"exemplif\w*", r"cutting[- ]edge", r"state[- ]of[- ]the[- ]art",
        r"world[- ]class", r"best[- ]in[- ]class", r"innovative", r"revolutionary", r"transformative",
        r"unlock\w*", r"empower\w*", r"elevat\w*")),
    ("§23", "knowledge disclaimer", 3, _rx(
        r"not (?:widely|publicly|extensively) (?:documented|available|disclosed)", r"based on available information",
        r"while specific details are", r"maintains a low profile", r"it is believed that")),
    ("§22", "chatbot leftover", 5, _rx(
        r"i hope this helps", r"great question", r"would you like me to", r"let me know if you'?d like me",
        r"here is an? (?:overview|summary|breakdown)", r"as an ai")),
]
TRIAD = re.compile(r"\b[\w'-]+(?: [\w'-]+){0,2}, [\w'-]+(?: [\w'-]+){0,2},? (?:and|or) [\w'-]+", I)
SENT = re.compile(r"[^.!?\n]+[.!?]?")


def find(text: str) -> dict:
    """Return {'penalty': float, 'notes': [str]} for tells still present in `text`."""
    penalty, notes = 0.0, []
    for sec, label, w, rx in DETECT:
        hits = [m.group(0).strip(" ,") for m in rx.finditer(text)]
        if hits:
            penalty += w * len(hits)
            sample = ", ".join(dict.fromkeys(h.lower()[:40] for h in hits[:3]))
            notes.append(f"{label} {sec}: {sample}")
    triads = len(TRIAD.findall(text))
    if triads >= 2:  # §6: one list of three is normal; a habit of them is the tell
        penalty += 1.5 * (triads - 1)
        notes.append(f"{triads} lists of three §6")
    starts = [s.strip().split()[0].lower() for s in SENT.findall(text) if s.strip().split()]
    for a, b, c in zip(starts, starts[1:], starts[2:]):
        if a == b == c and a not in {"-", "*"}:
            penalty += 2
            notes.append(f"three sentences in a row start with '{a}' §7")
            break
    lengths = [len(s.split()) for s in SENT.findall(text) if s.strip()]
    if len(lengths) >= 4:  # human prose varies sentence length; uniform length reads machine-made
        mean = sum(lengths) / len(lengths)
        spread = (sum((n - mean) ** 2 for n in lengths) / len(lengths)) ** 0.5
        if mean and spread / mean < 0.3:
            penalty += 2
            notes.append("sentence lengths too uniform")
    return {"penalty": round(penalty, 2), "notes": notes}
