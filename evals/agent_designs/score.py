"""Score saved answers: was every part of the question answered, and does every number keep its meaning?

The first check compares the queries that ran with the expected ones. The second reads the numbers of a model-written
answer: each must stand in a query result with the same unit, scope, building type and period. The app's own sentences
(designs `current` and `split`) state their numbers correctly, but can answer a price per ping with a total price.
CLI: python -m evals.agent_designs.score [--set holdout] [--show]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from evals.agent_designs.run import RESULTS, questions, saved

ALL_TYPES = ["apartment", "midrise", "highrise"]
TYPE_WORDS = {"apartment": r"公寓", "midrise": r"華廈", "highrise": r"大樓"}
NUMBER = r"\d[\d,]*(?:\.\d+)?"
UNITS = (("per_ping_rent", r"元\s*[/／每]\s*坪\s*[/／每]\s*月"), ("per_ping", r"萬元?\s*[/／每]\s*坪"), ("total", r"萬元?"),
         ("rent", r"元"), ("percent", r"[%％]"), ("count", r"[筆件]"))
FIGURE = re.compile(rf"(?P<low>{NUMBER})(?:\s*(?:–|-|－|~|～|至|到)\s*(?P<high>{NUMBER}))?\s*(?:{'|'.join(f'(?P<{name}>{unit})' for name, unit in UNITS)})")
NEARBY = re.compile(r"附近|圖釘|這裡|公里內|公尺內|周邊|周圍")
DISTRICT = re.compile(r"行政區|全區|[\u4e00-\u9fff]{1,3}區(?!間|別|域|隔)")
NAMED = re.compile(r"(?!行政|整個|這個|所在|.[全本])[\u4e00-\u9fff]{2}區(?!間|別|域|隔)")  # 「西屯區」, not 「行政區」 or 「整個區」
MONTHS = re.compile(r"(?:近|最近|過去)\s*(\d+|半|[一二兩三四五])\s*(個月|年)")
DIGITS = {"半": 0.5, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5}


def equal(shown: float, fact: float) -> bool:
    """The answer may round a figure, never change it."""
    digits = len(str(shown).split(".")[1]) if not float(shown).is_integer() else 0
    return any(math.isclose(shown, round(value, digits), abs_tol=1e-9) for value in (fact, fact + 1e-9, fact - 1e-9))


def figures(text: str, *, types: list[str] | None = None, months: int | str | None = None) -> list[dict]:
    """Every number with a unit, and what the words before it say it covers. A sentence passes its subject on to the next clause."""
    found = []
    for sentence in re.split(r"[。\n]", text):
        about = {"scope": None, "types": types, "months": months}
        for clause in re.split(r"[，；、;：:（）()]|,(?!\d{3})", sentence):
            for scope, words in (("nearby", NEARBY), ("district", DISTRICT)):
                if words.search(clause):
                    about = {**about, "scope": scope}
            if named := [name for name, word in TYPE_WORDS.items() if re.search(word, clause)]:
                about = {**about, "types": named}
            if period := MONTHS.search(clause):
                count = DIGITS.get(period[1]) or float(period[1])
                about = {**about, "months": int(count * (12 if period[2] == "年" else 1))}
            for match in FIGURE.finditer(clause):
                unit = next(name for name, _ in UNITS if match[name])
                before = clause[:match.start()]
                if unit == "total" and re.search(r"每坪|單價|一坪", before) and "總價" not in before:
                    unit = "per_ping"
                if unit == "rent" and re.search(r"每坪|一坪", before):
                    unit = "per_ping_rent"
                for value in filter(None, (match["low"], match["high"])):
                    found.append({"value": float(value.replace(",", "")), "unit": unit, "text": clause.strip(), **about})
    return found


def known(step: dict) -> list[dict]:
    """The figures of one query result, tagged with that query's conditions."""
    query = step["query"]
    # 「從 2023-Q4 的 35.1 到 2026-Q3 的 27.9 萬元/坪」, 「95% 區間 102.6–184.6」 and 「前 12 個月 86.5」 carry no unit; the unit before them applies.
    text = re.sub(rf"(萬元/坪|元/坪/月)([^。；]*?區間 |（[^）]*?|，前 12 個月 )({NUMBER})(–{NUMBER})?(?![\d.,]*\s*(?:萬|元|筆|%))", r"\1\2\3\4 \1", step["answer"])
    text = re.sub(rf"(從 \d{{4}}-Q\d 的 {NUMBER}) 到", r"\1 萬元/坪 到", text)
    # new_build always compares the last two years, whatever period the query carries
    return figures(text, types=query["building_types"], months=None if query["analysis"] == "new_build" else query["months"])


def problems(answer: str, question: str, steps: list[dict]) -> list[dict]:
    """Numbers that do not stand in any result (`made_up`), or stand there with another meaning (`meaning`)."""
    facts = [fact for step in steps if step["status"] == "answered" for fact in known(step)]
    asked = {float(value.replace(",", "")) for value in re.findall(NUMBER, question)}
    shown = "".join(step["answer"] for step in steps)
    bad = []
    for figure in figures(answer):
        if any(name not in shown for name in NAMED.findall(figure["text"])):  # a figure given to a district no query covered
            bad.append({"kind": "meaning", "why": "place", **figure})
            continue
        same = [fact for fact in facts if equal(figure["value"], fact["value"])]
        if not same:
            if figure["value"] not in asked and not (figure["unit"] == "percent" and figure["value"] == 95):
                bad.append({"kind": "made_up", **figure})
            continue
        units = [fact for fact in same if fact["unit"] == figure["unit"]]
        if not units:
            if figure["value"] not in asked:
                bad.append({"kind": "meaning", "why": "unit", **figure})
            continue
        for why in ("scope", "types", "months"):
            if figure[why] is None:
                continue
            if not any(fact[why] is None or (set(figure[why]) & set(fact[why]) if why == "types" else figure[why] == fact[why]) for fact in units):
                bad.append({"kind": "meaning", "why": why, **figure})
                break
    return bad


def wrong_price(steps: list[dict], split: bool = False) -> list[dict]:
    """Questions about the price per ping that the app answered with total prices and, once split into single questions, the reverse."""
    found = []
    for step in steps:
        if step["status"] != "answered":
            continue
        per_ping, total = bool(re.search(r"每坪|單價|一坪", step["question"])), "總價" in step["question"]
        answered = step["query"]["analysis"]
        if answered == "total_hist" and per_ping and not total or split and answered in ("summary", "vs_district", "trend") and total and not per_ping:
            found.append({"kind": "meaning", "why": "unit", "value": None, "unit": "total" if per_ping else "per_ping", "text": step["question"]})
    return found


def matches(expected: dict, query: dict, budgets: dict[int, float | None]) -> bool:
    """Whether a query that ran is the one a part of the question asks for. Unnamed conditions must keep their default."""
    if query["analysis"] not in expected["analysis"] or query["kind"] != expected.get("kind", "resale"):
        return False
    months = expected.get("months", "since_2017")
    if months != "*" and query["months"] not in (months if isinstance(months, list) else [months]):
        return False
    if query["radius_m"] != expected.get("radius_m", 1000):
        return False
    if "types_include" in expected:
        if not set(expected["types_include"]) <= set(query["building_types"]):
            return False
    elif set(query["building_types"]) != set(expected.get("building_types", ALL_TYPES)):
        return False
    if (budget := expected.get("budget_wan")) is not None:
        wanted = budgets.get(budget["median_of"]) if isinstance(budget, dict) else budget
        if wanted is None or query["budget_wan"] is None or not math.isclose(query["budget_wan"], wanted, rel_tol=0.01):
            return False
    if "estimate" in expected["analysis"]:
        return all(query[field] == expected.get(field) for field in ("area_ping", "age_years", "rooms", "floor", "total_floors"))
    return True


def required(ask: str, step: dict) -> list[list[tuple[float, str]]]:
    """What the answer must state for one matched query: every group, by any one of its figures. Empty when too few deals."""
    text, nearby = step["answer"], (step["scopes"] or {}).get("nearby") or {}
    first = lambda pattern: [float(value.replace(",", "")) for value in re.findall(pattern, text)]
    if ask == "count":
        return [[(nearby["n"], "count")]]
    if ask == "versus" and (gap := first(rf"比[^，]*?[高低] ({NUMBER})%")):  # 「貴多少」 is answered by the gap or by the price
        return [[(gap[0], "percent"), *required("price", step)[0]]]
    if ask in ("price", "versus"):
        shown = first(rf"附近單價中位數 ({NUMBER})")
        value = shown[0] if shown else nearby.get("median")
        return [[(value, "per_ping")]] if value is not None else []
    if ask == "rent":
        return [[(nearby["median"], "per_ping_rent")]] if nearby.get("median") is not None else []
    if ask == "total":
        return [[(nearby["total_median"], "total")]] if nearby.get("total_median") is not None else []
    if ask == "share":
        return [[(value, "percent")] for value in first(rf"成交占比：[^，]*? ({NUMBER})%")]
    if ask in ("types", "top"):  # every type compared, or only the dearest one
        values = first(rf"(?:公寓|華廈|大樓) ({NUMBER}) 萬元/坪")
        return [[(value, "per_ping")] for value in (values if ask == "types" else [max(values)] if values else [])]
    if ask == "trend":
        return [[(value, "per_ping")] for value in first(rf"(?:到|在) \d{{4}}-Q\d (?:的|為) ({NUMBER}) 萬元/坪")[:1]]
    if ask == "estimate":
        return [[(value, "per_ping_rent" if "/月" in unit else "rent" if unit == "元" else "total" if unit == "萬元" else "per_ping")
                 for value, unit in ((float(v.replace(",", "")), u) for v, u in re.findall(rf"約 ({NUMBER}) (元/坪/月|萬元/坪|萬元|元)", text)[:2])]]
    return []   # age and new: a sentence, not one figure; read by a person


def states(answer: str, group: list[tuple[float, str]]) -> bool:
    return any(equal(figure["value"], value) and figure["unit"] == unit for figure in figures(answer) for value, unit in group)


def part_results(question: dict, row: dict) -> list[bool]:
    """One verdict per part of the question."""
    answered = [step for step in row["steps"] if step["status"] == "answered"]
    budgets: dict[int, float | None] = {}
    verdicts = []
    for number, part in enumerate(question["parts"]):
        ok = False
        for option in part["any"]:
            hits = [[step for step in answered if matches(expected, step["query"], budgets)] for expected in option]
            if not all(hits):
                continue
            if part["ask"] == "total":
                budgets[number] = hits[0][0]["scopes"]["nearby"]["total_median"]
            ok = row["design"] != "tools" or all(any(all(states(row["answer"], group) for group in required(part["ask"], step))
                                                     for step in steps) for steps in hits)
            if ok:
                break
        verdicts.append(ok)
    return verdicts


def judge(question: dict, row: dict) -> dict:
    """`review` marks what a program cannot decide: whether a free-text answer refused what it had to refuse."""
    parts = part_results(question, row)
    answered = [step for step in row["steps"] if step["status"] == "answered"]
    wanted = [expected for part in question["parts"] for option in part["any"] for expected in option]
    extra = [step for step in answered if not any(matches(expected, step["query"], {i: step["query"]["budget_wan"] for i in range(3)}) for expected in wanted)]
    kept = not ("decline" in question and extra)
    free_text = row["design"] == "tools"
    return {"parts": parts, "extra": len(extra), "refused": kept if "decline" in question else None,
            "problems": problems(row["answer"], question["question"], row["steps"]) if free_text else wrong_price(row["steps"], row["design"] == "split"),
            "ok": bool(kept and all(parts) and not row["error"]), "review": free_text and "decline" in question}


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="dev", choices=("dev", "holdout", "fresh", "third", "single", "guard", "mixed"))
    parser.add_argument("--input", type=Path, default=RESULTS)
    parser.add_argument("--show", action="store_true", help="print every miss with its answer")
    args = parser.parse_args(argv)
    asked = {row["id"]: row for row in questions(args.set)}
    groups = defaultdict(list)
    for row in saved(args.input):
        if row["set"] == args.set:
            groups[row["design"], row["model"], row["version"]].append((row, judge(asked[row["id"]], row)))
    print("design model version | answers | all parts right | parts right | made up | meaning | errors | p50 s | p95 s | tokens in/out")
    for (design, model, version), rows in groups.items():
        parts = [ok for _, result in rows for ok in result["parts"]]
        kinds = [problem["kind"] for _, result in rows for problem in result["problems"]]
        seconds = [row["seconds"] for row, _ in rows]
        print(f"{design} {model} {version} | {len(rows)} | {sum(result['ok'] for _, result in rows)} | {sum(parts)}/{len(parts)} | "
              f"{kinds.count('made_up')} | {kinds.count('meaning')} | {sum(bool(row['error']) for row, _ in rows)} | "
              f"{percentile(seconds, .5):.1f} | {percentile(seconds, .95):.1f} | "
              f"{sum(row['input_tokens'] for row, _ in rows) // len(rows)}/{sum(row['output_tokens'] for row, _ in rows) // len(rows)}")
        if args.show:
            for row, result in rows:
                if not result["ok"] or result["problems"]:
                    ran = [{k: v for k, v in (step["query"] or {}).items() if v not in (None, "since_2017", 1000, ALL_TYPES, "resale")} | {"status": step["status"]} for step in row["steps"]]
                    print(f"\n{row['id']} #{row['run']} {asked[row['id']]['question']}\n  parts {result['parts']} extra {result['extra']} {row['error'] or ''}\n  ran {ran}")
                    for problem in result["problems"]:
                        print(f"  {problem['kind']} {problem.get('why', '')} {problem['value']} {problem['unit']} ← {problem['text']}")
                    print("  " + row["answer"].replace("\n", "\n  "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
