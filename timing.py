"""Calendar evidence for a prospect's rollout. No meeting dates are selected here."""

from dataclasses import dataclass
from datetime import date
import re

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
MONTH_NAMES = {word.lower(): i for i, name in enumerate(MONTHS, 1) for word in (name, name[:3])}
MONTH_NAMES["sept"] = 9
MONTH = r"(?:" + "|".join(MONTH_NAMES) + r")"
POSITIONS = {"start": 0, "beginning": 0, "early": 0, "middle": 1, "mid": 1, "end": 2, "late": 2}
QUARTER = r"(?:q\s*[1-4]|quarter (?:one|two|three|four|[1-4])|(?:first|second|third|fourth) quarter|next quarter)"
PERIOD = re.compile(
    r"\b(?:(?P<position>start|beginning|early|middle|mid|end|late)(?:\s+of)?(?:\s+the)?[\s-]+)?"
    rf"(?P<period>{QUARTER}|{MONTH})\b"
    r"(?:,?\s+(?:of\s+)?(?P<year>20\d{2}|next year|this year))?", re.I)
OFFSET = re.compile(r"\b(?:in\s+)?([1-9]\d{0,2}|one|two|three)\s+months?(?:['’]?\s+time)?\b", re.I)


@dataclass(frozen=True)
class Window:
    group: str | None
    label: str = ""
    issue: str = ""
    choices: tuple[str, ...] = ()


def today():
    return date.today()


def month_after(base, count):
    year, m = divmod(base.year * 12 + base.month - 1 + count, 12)
    return f"{MONTHS[m]} {year}"


def _group(distance):
    if distance == 0:
        return "immediate"
    if distance == 1:
        return "next_month"
    if distance <= 3:
        return "this_quarter"
    return "this_year" if distance <= 12 else "exploring"


def calendar_window(raw, base=None):
    """Distinguish no calendar evidence (None) from an unresolved date (group=None)."""
    base = base or today()
    text = raw.strip().lower()
    # "We may start in Q1" has one date. May can also be a modal verb.
    periods = [m for m in PERIOD.finditer(text) if not (
        m["period"] == "may" and not m["year"] and
        re.match(r"\s+(?:we|i|you|they|be|want|need|start|begin|have|go|look|decide|launch|roll)\b",
                 text[m.end():]))]
    offsets = list(OFFSET.finditer(text))
    if not periods and not offsets:
        return None
    if re.search(r"\b(?:fiscal|fy\s*\d*)\b", text):
        return Window(None, issue="I don't know when your fiscal year begins.")
    if re.search(r"\b(?:no|not|never|unknown|unsure|don't|can't)\b", text):
        return Window(None, issue="I'm not sure which start time you prefer.")
    if len(periods) + len(offsets) != 1:
        matches = sorted(periods + offsets, key=lambda m: m.start())
        if len(periods) == len(offsets) == 1 and re.fullmatch(
                r"[\s,]*(?:means|meaning|which is|that is|i mean)(?: in)?\s*",
                text[matches[0].end():matches[1].start()]):
            first, second = (calendar_window(item.group(), base) for item in matches)
            if first and second and first.label and first.label == second.label:
                return first
        choices = ()
        if len(matches) == 2:
            left, right = matches
            separator = text[left.end():right.start()].strip(" ,")
            if (separator in {"or", "to", "through", "-", "–", "and"}
                    and (separator != "and" or re.search(r"\bbetween\b", text[:left.start()]))):
                choices = tuple(m.group().capitalize() for m in matches)
                if len(periods) == 2 and not left["year"] and right["year"]:
                    # Preserve a shared year. Don't invent the first year across a rollover.
                    year = right["year"]
                    choices = (f"{choices[0]} {year}", choices[1].replace(" of ", " "))
                    def month_index(match):
                        window = calendar_window(match["period"], date(base.year, 1, 1))
                        return MONTH_NAMES.get(window.label.split(" ")[0].lower(), 0)
                    if month_index(left) > month_index(right):
                        return Window(None, issue="That range may cross a year boundary. Which month and year should I use?")
                if separator != "or":
                    return Window(None, issue="That's a useful window.", choices=choices)
        return Window(None, issue="I heard more than one possible start time.", choices=choices)
    if offsets:
        n = offsets[0][1]
        count = int(n) if n.isdigit() else {"one": 1, "two": 2, "three": 3}[n]
        return Window(_group(count), month_after(base, count))
    match = periods[0]
    period, year, position = match["period"], match["year"], match["position"]
    preceding_year = re.search(r"\b(20\d{2})[\s-]+$", text[:match.start()])
    if preceding_year and not year:
        year = preceding_year[1]
    target_year = int(year) if year and year.isdigit() else base.year + int(year == "next year")
    if period in MONTH_NAMES:
        # "May" can also be a modal verb.
        if period == "may" and not year and text[match.end():].strip(" .!?"):
            return None
        month = MONTH_NAMES[period]
        whole_quarter = False
    else:
        if period == "next quarter":
            month = ((base.month - 1) // 3 + 1) * 3 + 1
            if month == 13:
                target_year, month = base.year + 1, 1
            month += POSITIONS.get(position, 0)
        else:
            if period[-1].isdigit():
                q = int(period[-1])
            elif period.startswith("quarter "):
                q = ("one", "two", "three", "four").index(period.split()[-1]) + 1
            else:
                q = ("first", "second", "third", "fourth").index(period.split()[0]) + 1
            month = 3 * (q - 1) + 1 + POSITIONS.get(position, 0)
        whole_quarter = position is None
    distance = 12 * (target_year - base.year) + month - base.month
    if distance + (2 if whole_quarter else 0) < 0:
        if year:
            return Window(None, issue=f"That period in {target_year} has already passed.")
        target_year += 1
        distance += 12
    if whole_quarter:
        label = f"{MONTHS[month-1]} to {MONTHS[month+1]} {target_year}"
        return Window("this_quarter" if distance <= 3 else _group(distance), label)
    return Window(_group(distance), f"{MONTHS[month-1]} {target_year}")
