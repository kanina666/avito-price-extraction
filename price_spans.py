"""Candidate generation and features for extractive price prediction."""

import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache


H = r"[ \t\u00a0\u202f]"
NUM = re.compile(rf"\d+(?:(?:{H}+(?=\d{{3}}(?!\d))|[.,])\d+)*")
PREFIX = re.compile(rf"([₽$€]){H}*$")
CURRENCY = r"(?:₽|€|\$|рублей|рубля|рубль|руб\.?|р\.?|рur|rub|usd|eur|доллар(?:ов|а)?|евро)"
THOUSANDS = rf"(?:тысяч(?:ами|ах|и|у|а)?|тыщ(?:и|у|а)?|тыс\.?|кир(?:о)?в|косар(?:ей|я)?|[кk]|т\.?{H}*р\.?|[тt]\.?)"
MILLIONS = r"(?:миллион(?:ов|а)?|млн\.?|мильон(?:ов|а)?|лям(?:ов|а)?|лямон|лимон(?:ов|а)?|мл\.?|[мm])"
UNIT = rf"(?P<scale>{MILLIONS}|{THOUSANDS})(?![а-яёa-z])(?:{H}*(?P<currency>{CURRENCY})(?![а-яёa-z]))?"
TAIL = re.compile(rf"{H}*(?:{UNIT}|(?P<plain>{CURRENCY})(?![а-яёa-z]))", re.I)
RANGE = re.compile(rf"{H}*(?:[-–—/]|до\b|или\b){H}*", re.I)
THOUSANDS_VALUE = re.compile(THOUSANDS, re.I)
SCALE_OR_CURRENCY = re.compile(rf"(?:{THOUSANDS}|{MILLIONS}|{CURRENCY})", re.I)

WORD_FORMS = {
    1: "один одна одну одно",
    1.5: "полтора полторы",
    2: "два две двух",
    3: "три трех трёх",
    4: "четыре четырех четырёх",
    5: "пять пяти",
    6: "шесть шести",
    7: "семь семи",
    8: "восемь восьми",
    9: "девять девяти",
    10: "десять",
    11: "одиннадцать",
    12: "двенадцать",
    13: "тринадцать",
    14: "четырнадцать",
    15: "пятнадцать",
    16: "шестнадцать",
    17: "семнадцать",
    18: "восемнадцать",
    19: "девятнадцать",
    20: "двадцать",
    30: "тридцать",
    40: "сорок",
    50: "пятьдесят пятьсят",
    60: "шестьдесят",
    70: "семьдесят",
    80: "восемьдесят",
    90: "девяносто",
    100: "сто ста сотня сотню сотку сотка сотен",
    200: "двести двухсот",
    250: "двестиписят",
    300: "триста трехсот трёхсот",
    400: "четыреста",
    500: "пятьсот",
    600: "шестьсот",
    700: "семьсот",
    800: "восемьсот",
    900: "девятьсот",
    1000: "тысяча тысячу тысячи тысяч тыс",
    1_000_000: "миллион миллиона миллионов мильон лям ляма лямов лямон",
    500_000: "полмиллиона",
    10_000: "десятку десятка",
    50_000: "полтинник",
}
WORD_VALUE = {word: value for value, forms in WORD_FORMS.items() for word in forms.split()}
WORD = r"[а-яё]+"
TOKEN = re.compile(WORD, re.I)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    amount: float
    multiplier: int = 1
    kind: str = "number"
    variant: str = "full"
    range_role: int = 0  # -1 = lower bound, +1 = upper bound


def number_value(surface):
    number = re.sub(H, "", surface)
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", number):
        return float(re.sub(r"[.,]", "", number))
    try:
        return float(number.replace(",", "."))
    except ValueError:
        return float(re.split(r"[.,]", number)[0])


def word_value(tokens):
    total = subtotal = 0
    for token in tokens:
        value = WORD_VALUE[token]
        if value in (1_000, 1_000_000):
            total += (subtotal or 1) * value
            subtotal = 0
        else:
            subtotal += value
    return total + subtotal


def with_units(text, start, end, amount, kind="number"):
    """Keep raw offsets for the full form and plausible annotation boundaries."""
    tail = TAIL.match(text, end)
    if not tail:
        return [Span(start, end, amount, kind=kind)]
    scale = tail["scale"]
    multiplier = 1
    if scale:
        multiplier = 1000 if THOUSANDS_VALUE.fullmatch(scale) else 1_000_000
    amount *= multiplier
    spans = [
        Span(start, tail.end(), amount, multiplier, kind),
        Span(start, end, amount, multiplier, kind, "bare"),
    ]
    if text[tail.end() - 1] == ".":
        spans.append(Span(start, tail.end() - 1, amount, multiplier, kind, "no_period"))
    if scale and tail["currency"]:
        scale_end = tail.end("scale")
        spans.append(Span(start, scale_end, amount, multiplier, kind, "scale_only"))
        if text[scale_end - 1] == ".":
            spans.append(Span(start, scale_end - 1, amount, multiplier, kind, "scale_only"))
    return spans


def add_range_roles(text, groups):
    for (current_start, current), (next_start, following) in zip(groups, groups[1:]):
        if not any(RANGE.fullmatch(text[item.end:next_start]) for item in current):
            continue
        first, second = current[0], following[0]
        multiplier = second.multiplier if first.multiplier == 1 else 1
        current[:] = [
            replace(item, amount=item.amount * multiplier, range_role=-1) for item in current
        ]
        following[:] = [replace(item, range_role=1) for item in following]


def extract_spans(text, *, expanded=True):
    """Extract price-like substrings from one message without changing its text."""
    groups = []
    for match in NUM.finditer(text):
        start, end = match.span()
        amount = number_value(match.group())
        if not math.isfinite(amount):
            continue
        spans = with_units(text, start, end, amount)
        prefix = PREFIX.search(text[:start])
        if prefix:
            spans = [
                replace(item, start=prefix.start(), variant="prefix") for item in spans
            ] + spans
        groups.append((start, spans))

    if expanded:
        matches = list(TOKEN.finditer(text))
        token_index = 0
        while token_index < len(matches):
            first = matches[token_index]
            token = first.group().lower()
            if token not in WORD_VALUE:
                token_index += 1
                continue
            run = [first]
            token_index += 1
            while token_index < len(matches) and len(run) < 6:
                after = matches[token_index]
                if after.group().lower() not in WORD_VALUE or not text[run[-1].end():after.start()].isspace():
                    break
                run.append(after)
                token_index += 1

            # Shorter boundaries also cover labels such as the number without a currency.
            for start_i, left in enumerate(run):
                if start_i == 0:
                    ends = range(len(run) - 1, -1, -1)
                else:
                    ends = (len(run) - 1, start_i)
                spans = []
                for end_i in dict.fromkeys(ends):
                    right = run[end_i]
                    tokens = [m.group().lower() for m in run[start_i:end_i + 1]]
                    current = with_units(text, left.start(), right.end(), word_value(tokens), "word")
                    spans.extend(
                        current if end_i == len(run) - 1 else
                        [replace(item, variant="word_part") for item in current]
                    )
                groups.append((left.start(), spans))

    groups.sort(key=lambda group: group[0])
    add_range_roles(text, groups)
    spans = [span for _, group in groups for span in (group if expanded else group[:1])]
    # The first version keeps range metadata when spans share the same offsets.
    by_offsets = {}
    for span in spans:
        by_offsets.setdefault((span.start, span.end), span)
    return list(by_offsets.values())


POSITIVE_PATTERNS = {
    "za": r"\bза\s*$",
    "budget": r"\b(?:бюджет\w*|максимум\w*|не\s+больше|не\s+более|предел\w*|потолок|до|располага\w*)\s*[:=]?\s*$",
    "take": r"\b(?:забер\w*|забир\w*|купл\w*|взял\w*|возьм\w*|беру|забрать|купить|заберете)\b",
    "offer": r"\b(?:предлага\w*|предлож\w*|готов\w*|дава(?:йте|й)|согла\w*|устро\w*|подойде\w*|подойдё\w*|могу|могли|можно|получится)\b",
    "give": r"\b(?:отда(?:м|дите|шь|ть|ли|л\w*)|уступ(?:ите|ишь|ите\s+за)|прода(?:дите|шь|ть))\b",
    "money": r"\b(?:цена|сумма|деньг\w*|оплач\w*|заплачу|дам|оплата|рублей|скин\w*|торг\w*)\b",
}
NEGATIVE_PATTERNS = {
    "shipping": r"\b(?:достав\w*|пересыл\w*|почт\w*|авито\s*достав\w*)\b",
    "discount": r"\b(?:скидк\w*|дешевле|сброс\w*|скин\w*|сниз\w*|убав\w*|минус)\b",
    "trade": r"\b(?:обмен\w*|доплат\w*|меняю|махн\w*)\b",
    "schedule": r"\b(?:час\w*|минут\w*|дн(?:я|ей|ем)|лет|летн\w*|год\w*|завтра|сегодня|вечера|утра|месяц\w*|недел\w*)\b",
    "units": r"\b(?:км|мм|см|штук\w*|шт|гб|gb|кг|литр\w*|соток|кв|этаж\w*|колес\w*|лошад\w*)\b|%",
    "listing": r"\b(?:объявлен\w*|указан\w*|написан\w*|реальн\w*\s+цен\w*|прода[её]те|продают)\b",
    "rejection": r"\b(?:дорого|отказ\w*|не\s*(?:готов\w*|интерес\w*|могу|устраива\w*|заберу|возьму))\b",
}
CUES = {name: re.compile(pattern, re.I) for name, pattern in
        (POSITIVE_PATTERNS | NEGATIVE_PATTERNS).items()}
AGREEMENT = re.compile(r"\b(?:хорошо|соглас\w*|договорил\w*|лады|устроит|подходит|ок|заберу|беру|возьму)\b", re.I)
SELLER_REPLY = re.compile(r"\b(?:забирай\w*|отдам|соглас\w*|хорошо|приезжа\w*|нет|минимум|не\s+продам)\b", re.I)
HARD_NEXT = re.compile(r"^\s*(?:%|лет\b|год\w*\b|ч(?:ас\w*)?\b|мин(?:ут\w*)?\b|шт\b|штук\w*\b|км\b|кг\b|мм\b|см\b|gb\b|гб\b|этаж\w*\b|соток\b)", re.I)
PRICE_SHAPE = re.compile(r"\d")
MASK_NUM = re.compile(r"\d+")
WHITESPACE = re.compile(r"\s+")


@lru_cache(maxsize=24_000)
def normalized(text):
    return WHITESPACE.sub(" ", MASK_NUM.sub("#", text.lower().replace("ё", "е"))).strip()


def simple_offer(text, span):
    """A lexical baseline, with the highest match chosen at dialogue level."""
    if span.range_role == -1 or span.variant == "bare":
        return False
    left = text[max(0, span.start - 45):span.start]
    right = text[span.end:span.end + 45]
    if HARD_NEXT.search(right) or CUES["trade"].search(left + " " + right):
        return False
    explicit = CUES["za"].search(left) or CUES["budget"].search(left)
    local = left + " " + right
    if CUES["discount"].search(local) and not explicit:
        return False
    return bool(explicit or any(CUES[key].search(local) for key in ("take", "offer", "give")))


def rule_baseline(messages, *, use_context=True):
    matches = [
        (span.amount, span.end - span.start, message["text"][span.start:span.end])
        for message in messages if not message["side"]
        for span in extract_spans(message["text"], expanded=False)
        if span.range_role != -1 and (not use_context or simple_offer(message["text"], span))
    ]
    return max(matches)[2] if matches else "NONE"


def message_neighbors(messages, index):
    previous = messages[index - 1] if index else None
    following = messages[index + 1] if index + 1 < len(messages) else None
    return previous, following


def candidate_rows(dialogue):
    messages = dialogue.messages
    proposals = []
    seller_amounts = Counter()
    for index, message in enumerate(messages):
        text = message["text"]
        if message["side"]:
            seller_amounts.update({s.amount for s in extract_spans(text, expanded=False)})
        else:
            proposals.extend((index, span) for span in extract_spans(text))
    if not proposals:
        return []

    occurrences = {(i, s.start, s.amount) for i, s in proposals}
    counts = Counter(amount for _, _, amount in occurrences)
    per_message = Counter((i, s.start) for i, s in proposals)
    message_counts = Counter(i for i, _ in per_message)
    sorted_amounts = sorted(counts)
    amount_ranks = {amount: r for r, amount in enumerate(sorted_amounts)}
    biggest = sorted_amounts[-1]
    n_buyer = sum(not message["side"] for message in messages)
    first_hit, last_hit = proposals[0][0], proposals[-1][0]
    rows = []

    for index, span in proposals:
        text = messages[index]["text"]
        surface = text[span.start:span.end]
        previous, following = message_neighbors(messages, index)
        before_text = previous["text"] if previous else ""
        after_text = following["text"] if following else ""
        left, right = text[:span.start], text[span.end:]
        near_left, near_right = left[-44:], right[:44]
        local = near_left + " " + near_right
        suffix = "" if span.kind == "word" else PRICE_SHAPE.sub("", surface).strip()

        row = {
            "row_id": dialogue.Index,
            "message_index": index,
            "start": span.start,
            "end": span.end,
            "surface": surface,
            "vertical": dialogue.vertical,
            "kind": span.kind,
            "variant": span.variant,
            "suffix": normalized(suffix) or "_",
            "shape_text": normalized(surface),
            "local_text": f"{normalized(left[-105:])} @price@ {normalized(right[:105])}",
            "neighbor_text": (
                f"@{'seller' if previous and previous['side'] else 'buyer'}before@ "
                f"{normalized(before_text[-110:])} "
                f"@{'seller' if following and following['side'] else 'buyer'}after@ "
                f"{normalized(after_text[:110])}"
            ),
            "amount_log": math.log10(max(1, span.amount)),
            "amount_rank": amount_ranks[span.amount],
            "amount_rank_fraction": amount_ranks[span.amount] / max(1, len(sorted_amounts) - 1),
            "amount_to_max_log": math.log10(max(1, biggest)) - math.log10(max(1, span.amount)),
            "amount_count": counts[span.amount],
            "seller_amount_count": seller_amounts[span.amount],
            "n_amounts": len(counts),
            "n_spans_in_message": message_counts[index],
            "n_span_versions": per_message[index, span.start],
            "n_messages": len(messages),
            "n_buyer": n_buyer,
            "relative_turn": index / max(1, len(messages) - 1),
            "is_first_price_turn": int(index == first_hit),
            "is_last_price_turn": int(index == last_hit),
            "turns_after": len(messages) - index - 1,
            "relative_start": len(left) / max(1, len(text)),
            "message_chars": len(text),
            "left_chars": len(left.strip()),
            "right_chars": len(right.strip()),
            "span_chars": len(surface),
            "span_words": len(surface.split()),
            "n_digits": sum(char.isdigit() for char in surface),
            "n_zeros": surface.count("0"),
            "has_nbsp": int("\xa0" in surface or "\u202f" in surface),
            "span_has_dot": int("." in surface),
            "ends_period": int(surface.endswith(".")),
            "span_has_comma": int("," in surface),
            "span_prefix_currency": int(surface[0] in "₽$€"),
            "has_unit": int(bool(SCALE_OR_CURRENCY.search(suffix))),
            "range_role": span.range_role,
            "scale_log": math.log10(span.multiplier),
            "has_question": int("?" in text),
            "right_question": int(right.lstrip().startswith("?")),
            "right_unit": int(bool(TAIL.match(text, span.end))),
            "right_measure": int(bool(HARD_NEXT.search(near_right))),
            "left_letter": int(bool(left and left[-1].isalpha())),
            "right_letter": int(bool(right and right[0].isalpha())),
            "left_bracket": int(bool(left and left[-1] in "([«")),
            "right_bracket": int(bool(right and right[0] in ")]»")),
            "previous_is_seller": int(bool(previous and previous["side"])),
            "following_is_seller": int(bool(following and following["side"])),
            "seller_reply_cue": int(bool(following and following["side"] and SELLER_REPLY.search(after_text))),
            "agreement": int(bool(AGREEMENT.search(text))),
            "rule_hit": int(simple_offer(text, span)),
        }
        for key, pattern in CUES.items():
            row[f"cue_{key}"] = int(bool(pattern.search(near_left if key in {"za", "budget"} else local)))
        rows.append(row)
    return rows
