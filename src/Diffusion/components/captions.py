"""
Cleans the captions of the FFHQ dataset and makes shorter versions of them.

The captions were written by an AI model that looked at photos of real people. Its guesses
about race, ethnicity and health are removed, as well as readable text (such as names on
name tags). Left and right become "one" or "side", because training mirrors half the photos.
"""

import random
import re

PERSON = (
    r"(?:man|woman|boy|girl|baby|child|toddler|infant|newborn|person|individual|teenager"
    r"|teen|adult|lady|gentleman|male|female|kid|people|men|women|boys|girls|babies"
    r"|children|adults|femme|bride|swimmer)"
)
# Words that can stand between a race and the person, as in "white elderly man"
BETWEEN = (
    r"(?:young|older|old|elderly|middle-aged|teenage|pre-teen|adult|smiling|laughing|bald"
    r"|balding|bearded|freckled|blonde|blond|fair-skinned|light-skinned|dark-skinned|male"
    r"|female|albino|happy|sweaty)"
)
# Only ever used for people, so these are removed everywhere
ETHNIC = (
    r"(?:(?:(?:South|East|Southeast|Central|West|North)(?:ern)?[ -])?Asian"
    r"|Middle[ -]Eastern|Eastern European|Caucasian|Latina|Latino|Latinx|Hispanic"
    r"|Indigenous|African[ -]American|Jewish|Sikh|biracial|multiracial|mixed-race)"
)
# Also used for colours and things ("white shirt", "Brazilian flag"), so these are removed
# only in front of a person
ETHNIC_IF_PERSON = (
    r"(?:[Ww]hite|[Bb]lack|[Bb]rown|Native American|American|Indian|Japanese|Chinese|Korean"
    r"|Brazilian|Russian|German|Dutch|Norwegian|Singaporean|Egyptian|Australian|Canadian"
    r"|French|European|African|Arab|Mexican|Italian|British|Spanish|Thai|Vietnamese"
    r"|Filipino|Turkish|Persian|Irish|Swedish|Polish|Greek|Bengali|Hawaiian|Muslim|Hindu)"
)
CLOTHES = (
    r"(?:hat|bonnet|onesie|beanie|cap|outfit|shirt|t-shirt|bib|blanket|carrier|doll)"
)
HEALTH = (
    r"(?:Down syndrome|albinism|(?:an? )?(?:patch of |patches of )?vitiligo(?: patch(?:es)?)?"
    r"|(?:a )?cataracts?)"
)
BODY = (
    r"(?:ear|eye|eyebrow|eyelid|cheek|hand|arm|wrist|shoulder|nostril|temple|finger|thumb"
    r"|side|lens|corner|index finger|ring finger|palm|fist|forearm|jaw|earlobe|ears|eyes)"
)
TEXT = (
    r"(?:text|texts|lettering|letters?|words?|writing|numbers?|inscription|script|phrase"
    r"|names?|logos?|labels?|captions?|slogans?|initials|messages?|characters)\b"
)
QUOTE = r"\"[^\"]*\""


def fix_grammar(text):
    """Repairs spaces, commas and a/an after words have been removed."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r" ([,.])", r"\1", text)
    text = re.sub(r",(?:\s*,)+", ",", text)
    text = re.sub(
        r",? (?:and|or|with|with an?|and an?|that|featuring|on|of)(?=[,.]|$)", "", text
    )
    text = re.sub(r"\b(with|wearing|and|has|of|holding), (?:and )?", r"\1 ", text)
    text = re.sub(r"\band and\b", "and", text)
    text = re.sub(r",\.", ".", text)
    text = re.sub(rf"\b([Aa]n? [\w-]+), (?={PERSON}\b)", r"\1 ", text)  # "a bald, man"
    # Two things need no comma between them: "with glasses, and a beard"
    text = re.sub(
        r"\b(with|has|wearing) ([^,.]+), and ([^,.]+)(?=[,.])", r"\1 \2 and \3", text
    )
    text = re.sub(r"(?:\.\s*)+\.", ".", text)

    def article(match):
        vowel = re.match(
            r"(?!one\b|one-|uni|us\b|eu|U[A-Z])[aeiou]|hour|X-", match[2], re.I
        )
        return (
            ("A" if match[1][0] == "A" else "a") + ("n " if vowel else " ") + match[2]
        )

    return re.sub(r"\b([Aa]n?) ([\w'-]+)", article, text).strip(" ,")


def remove_ethnicity(text):
    text = re.sub(
        rf"(?:,? (?:and|with|of)|,) {ETHNIC} (?:features|descent|ethnicity)\b", "", text
    )
    text = re.sub(
        rf"\b{ETHNIC}(?:-presenting|-looking)?(?:,? (?:and|or) |/|,? )", "", text
    )
    return re.sub(
        rf"(?<!-)\b{ETHNIC_IF_PERSON}(?:-presenting|-looking)?(?:/|,? )"
        rf"(?=(?:{BETWEEN},? )*{PERSON}\b(?! {CLOTHES}))",
        "",
        text,
    )


def remove_health(text):
    place = r"(?: (?:on|in) (?:(?!\band\b)[^,.])*)?"
    text = re.sub(rf" (?:She|He) has {HEALTH}{place}\.", "", text)
    text = re.sub(rf"\b([Hh]as) {HEALTH}{place} and wears\b", "wears", text)
    text = re.sub(rf" with {HEALTH}{place},(?= (?:wearing|smiling|with)\b)", "", text)
    text = re.sub(rf"\b(with|has) {HEALTH}{place}, (?:and )?", r"\1 ", text)
    return re.sub(
        rf"(?:,? and|,? with|,) {HEALTH}(?: (?:on|in) [^,.]*?)?(?=[,.]| wearing| smiling| and|$)",
        "",
        text,
    )


def remove_text(text):
    """Removes quoted words, and the part of the sentence that introduces them."""
    text = re.sub(r"[“”]|''", '"', text)
    text = re.sub(r"(?<![\w])'([^']{1,60})'(?![\w])", r'"\1"', text)
    if '"' not in text:
        return text
    text = re.sub(r"([.,])\"", r'"\1', text)
    text = re.sub(rf"{QUOTE}(?:,? (?:and|or|&) {QUOTE}|, {QUOTE})*", '"x"', text)
    told = r"(?:reads?|reading|says?|saying|spells?|spelling|includes?|including|states?|stating|shows?|titled|labeled|labelled|named|called|dated)"
    after = (
        r"(?: (?:visible|written|printed|embroidered|displayed|partially visible|painted"
        rf"|engraved|stitched|patch|{TEXT})+)*(?: (?:on|across|in|above|below|behind) "
        r"(?:(?:the|his|her|their|its) \w+|it|them)\b)?"
    )
    # A whole sentence about text: 'Text on the helmet reads "x".'
    text = re.sub(
        rf"(?<=\.) [^.]*\b(?:{told}|[Tt]ext)\b[^.]*\"x\"[^.]*(?=\.)", "", text
    )
    # ' that says "x"', ' with the word "x" on it', ' with "x" text', ' and "x" written on it'
    some = rf"(?:(?:[\w-]+ ){{0,4}}?{TEXT} (?:{told} )?)?"
    text = re.sub(rf",? (?:that|which) {told} {some}\"x\"{after}", "", text)
    text = re.sub(rf",? {told} {some}\"x\"{after}", "", text)
    text = re.sub(
        rf",? (?:with|featuring|and|bearing|displaying|has) {some}\"x\"{after}",
        "",
        text,
    )
    # 'a "x" helmet' becomes "a helmet", and 'a red "x" and' becomes "a red logo and"
    text = re.sub(
        r"\"x\" (?!(?:and|or|on|with|in|at|visible|written|printed)\b)(?=[\w-])",
        "",
        text,
    )
    text = re.sub(
        r"\b(an?|the|[a-z]+(?:ed|en)|red|blue|green|white|black|yellow|gold) \"x\"",
        r"\1 logo",
        text,
    )
    return re.sub(r"\"x\" ?", "", text)


def remove_sides(text):
    """Replaces left and right, which are wrong in a mirrored photo."""
    side = r"(?:left|right)"
    whose = r"(?:his|her|their|its|the)"
    both = rf"{side}(?: and {side})?"
    text = re.sub(rf"\b(?:upper|top) {side}\b", "upper", text)
    text = re.sub(rf"\b(?:lower|bottom) {side}\b", "lower", text)
    text = re.sub(rf"\b{whose} {side} (?={BODY}\b)", "one ", text)
    text = re.sub(
        r"(?<=\. )(?:His|Her|Their|Its|The) " + side + rf" (?={BODY}\b)", "One ", text
    )
    text = re.sub(rf"\bto {whose} {both}(?: side)?\b", "to the side", text)
    text = re.sub(
        rf"\b(on|from|at|in) {whose} {both}(?: side)?\b", r"\1 one side", text
    )
    text = re.sub(
        rf"\b(?:facing|looking|turned|looks|glancing|gazing) {side}\b",
        "looking to the side",
        text,
    )
    return re.sub(rf"\b{side}(?:-hand)?\b ?", "", text)


def clean_caption(text):
    """
    Removes guesses about race, ethnicity and health, readable text, and left and right.

    Parameters:
        text (str): The original caption.

    Returns:
        str: The cleaned caption.
    """
    for step in (remove_text, remove_ethnicity, remove_health, remove_sides):
        text = step(text)
    text = fix_grammar(fix_grammar(text))
    return text if text.endswith((".", "!", "?")) else text + "."


OPENING = re.compile(
    r"^(?:an? )?(?:[\w-]+,? ){0,4}?(?:portrait|photo|headshot|illustration)(?: painting)? of ",
    re.I,
)
AGE = r"(?: in (?:his|her|their) (?:early |mid-|mid |late )?\d0s)?"
HEAD = re.compile(
    rf"((?:an?|the|two|three) )?((?:[\w'-]+,? ){{0,5}}?{PERSON}(?: {PERSON})?{AGE})(?=[ ,.])",
    re.I,
)
ACTIONS = (
    r"(?:smiling|laughing|looking|holding|speaking|standing|sitting|making|sticking|resting"
    r"|singing|eating|drinking|crying|yawning|puckering|blowing|squinting|winking|grimacing"
    r"|grinning|playing|talking|posing|facing|leaning|touching|covering|lying|sleeping|biting"
    r"|kissing|pointing|giving|gesturing|showing|swimming|reading|tilting|raising|frowning)"
)
# The start of a new detail
START = re.compile(
    rf"(with|wearing|against|in front of|dressed in|{ACTIONS})\b ?(.*)$", re.S
)
SUBJECT = re.compile(
    rf"(?:He|She|They|It|The {PERSON}|This {PERSON})(?: also)? (has|have|wears?|is|are|holds?) (.*)$",
    re.S,
)
ADJECTIVE = (
    r"(?:short|long|dark|light|curly|wavy|straight|thick|thin|full|bright|large|small|big|wide"
    r"|slight|messy|wet|slicked-back|black|brown|blonde|blond|gray|grey|red|white|blue|green"
    r"|graying|receding|round|colorful|bushy|neutral|serious|shoulder-length|thinning|soft"
    r"|chubby|warm|deep|pale|fair|rosy|tousled|spiky|braided|knitted|knit|gold|silver|pink)"
)
BACKGROUND = re.compile(
    r"\b(?:background|foreground|visible|behind|backdrop|outdoors|indoors|scene|one side|to the side"
    r"|next to|in front of|beside|around (?:him|her|them))\b"
)
OTHER_PERSON = re.compile(
    rf"\b(?:{PERSON}|baby's|another|someone|others?|both|hands? of)\b"
)


def split_details(text):
    """
    Splits a cleaned caption into the person and a list of details.

    Parameters:
        text (str): The cleaned caption.

    Returns:
        tuple: The person, such as "a young man", and a list of (link, detail) pairs, such as
            ("with", "a full beard") or ("", "smiling"). None if the caption has an unusual
            form.
    """
    body = OPENING.sub("", text, count=1)
    head = HEAD.match(body)
    if not head:
        return None
    sentences = re.split(r"(?<=[.!?]) ", body[head.end() :].strip(" ."))
    details = []
    for index, sentence in enumerate(sentences):
        sentence = sentence.strip(" .,")
        link = ""
        if index > 0:
            subject = SUBJECT.match(sentence)
            if not subject:
                continue  # about the background, or about somebody else
            verb, sentence = subject.groups()
            if verb in ("has", "have"):
                link = "with"
            elif verb.startswith("wear"):
                link = "wearing"
            elif verb.startswith("hold"):
                link = "holding"
        # Cut before ", ", " and a", " and wearing", ...
        cut = (
            rf",? and is |,? and has |, and |, "
            rf"| and (?=an? |his |her |their |with |wearing |{ACTIONS}\b)"
            r"|(?<=\w) (?=(?:wearing|against|in front of) )"
        )
        parts = [part for part in re.split(cut, sentence) if part]
        pending = ""
        for part in parts:
            part = pending + part.strip()
            pending = ""
            if re.fullmatch(
                rf"(?:(?:with|wearing) )?(?:an? )?(?:{ADJECTIVE} ?)+", part
            ):
                pending = part + ", "  # "long, dark hair" is one detail
                continue
            start = START.match(part)
            if start and start[1] in (
                "with",
                "wearing",
                "against",
                "in front of",
                "dressed in",
            ):
                link, part = start[1], start[2]
            elif start:
                link = ""
            elif link == "" and not re.match(r"(?:bald|shirtless|asleep)\b", part):
                continue
            if OTHER_PERSON.search(part):
                break  # what follows may describe the other person
            if (
                part
                and re.search(r"[a-z]{3}", part)
                and not re.fullmatch(r"(?:her|his|him)", part)
            ):
                details.append((link, part))
    return head[0].strip(), details


def join_details(person, details):
    """Writes a person and some details as one sentence without a full stop."""
    text = person
    groups = []
    for link, detail in details:
        if groups and groups[-1][0] == link and link:
            groups[-1][1].append(detail)
        else:
            groups.append((link, [detail]))
    for index, (link, items) in enumerate(groups):
        if len(items) > 2:
            listed = ", ".join(items[:-1]) + ", and " + items[-1]
        else:
            listed = " and ".join(items)
        comma = ", " if index or link == "" else " "
        text += comma + (link + " " if link else "") + listed
    return text


def shorten_caption(text, rng):
    """
    Makes short versions of a cleaned caption. Whole details are left out, so what remains
    is still true.

    Parameters:
        text (str): The cleaned caption.
        rng (random.Random): Chooses the details.

    Returns:
        tuple: A short caption with one or two details, a medium one with three or more, and
            a list of tags, such as "young man, full beard, smiling".
    """
    parts = split_details(text)
    if not parts:
        plain = OPENING.sub("", text, count=1).strip(" .")
        return plain, plain, plain
    person, details = parts
    visible = [
        (link, detail)
        for link, detail in details
        if link not in ("against", "in front of")
        and not re.search(r" (?:her|his|him|them)$", detail)
        and (detail.startswith("looking") or not BACKGROUND.search(detail))
        and len(detail.split()) <= 9
    ]

    def choose(count):
        chosen = sorted(rng.sample(range(len(visible)), min(count, len(visible))))
        return join_details(person, [visible[i] for i in chosen])

    short = choose(rng.choice((1, 2)))
    medium = choose(max(3, round(len(visible) * 0.6)))
    tags = [
        re.sub(r"^(?:an?|the|his|her|their) ", "", part, flags=re.I).replace(", ", " ")
        for part in (person, *(detail for _, detail in visible))
    ]
    return short, medium, ", ".join(dict.fromkeys(tags))
