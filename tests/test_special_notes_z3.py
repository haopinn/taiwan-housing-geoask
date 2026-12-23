"""成交底表｜用 Z3 證明特殊交易的備註規則：清單內的一般備註怎麼組合都不會誤判，最初核准要排除的仍然排除；dbt 的判斷與規則一致。

Z3 checks of the special-note rule over the words in the dbt seed. It proves string logic, not what a note means.

The rule: a special word leaves a deal out; a kin word does too, unless a transfer word stands in the same note.
"""
import re

import pytest
from z3 import And, Contains, InRe, Length, Not, Or, Re, Solver, Star, String, StringVal, Union, sat, unsat

from test_analysis_query import ROLES, TODAY, silver_book, source_row, write_batches

FIRST_APPROVED = ("特殊關係", "親友", "親屬", "親等", "急買急賣", "債權", "債務", "抵償", "瑕疵", "漏水", "海砂",
                  "輻射", "非自然", "標讓售", "標售", "合建", "建商與地主", "都更", "未登記建物", "持分", "贈與", "部分範圍")
ORDINARY = ("陽台外推", "其他增建", "頂樓加蓋", "夾層", "平台外推", "含傢俱設備費", "含租約", "毛胚屋", "夫妻換約", "配偶讓渡",
            "承租人購買", "股東間買賣", "預售屋、或土地及建物分件登記案件", "含土地增值稅或其他稅費", "；", "。")
NOTE = String("note")


def has(words):
    return Or([Contains(NOTE, StringVal(word)) for word in words])


def left_out(roles):
    return Or(has(roles["special"]), And(has(roles["kin"]), Not(has(roles["transfer"]))))


def solve(*claims):
    """The note that satisfies the claims, or None. An undecided question is a failure, never a pass."""
    solver = Solver()
    solver.set("timeout", 20_000)
    solver.add(*claims)
    result = solver.check()
    assert result in (sat, unsat), solver.reason_unknown()
    if result == unsat:
        return None
    return re.sub(r"\\u\{([0-9a-f]+)\}", lambda m: chr(int(m[1], 16)), solver.model()[NOTE].as_string())


def check_safety(roles):
    """No chain of ordinary remarks, however long, spells a keyword, not even across a joint."""
    for word in roles["special"] + roles["kin"]:
        found = solve(InRe(NOTE, Star(Union([Re(StringVal(o)) for o in ORDINARY]))), has([word]))
        assert found is None, f"{word}: {found}"


def check_progress(roles):
    """What the first approved list left out stays left out, transfer or not."""
    found = solve(has(FIRST_APPROVED), Not(left_out(roles)))
    assert found is None, found


def witnesses(roles):
    """Vacuity: every word alone changes some note's fate. Returns (notes left out, transfers kept)."""
    out, kept = [], []
    for role in ("special", "kin"):
        for word in roles[role]:
            fewer = {**roles, role: [w for w in roles[role] if w != word]}
            out.append(solve(left_out(roles), Not(left_out(fewer)), Length(NOTE) <= len(word) + 2))
            assert out[-1] is not None, f"{word} never decides anything"
    for word in roles["transfer"]:
        fewer = {**roles, "transfer": [w for w in roles["transfer"] if w != word]}
        kept.append(solve(left_out(fewer), Not(left_out(roles)), Length(NOTE) <= len(word) + 4))
        assert kept[-1] is not None, f"{word} never decides anything"
    return out, kept


def test_ordinary_remarks_never_spell_a_keyword():
    check_safety(ROLES)


def test_what_was_left_out_before_still_is():
    check_progress(ROLES)


def test_dbt_agrees_with_every_note_z3_finds(tmp_path):
    """Ties the model above to the SQL: a real build must decide each witness the same way."""
    out, kept = witnesses(ROLES)
    assert all(word in note for word, note in zip(ROLES["special"] + ROLES["kin"] + ROLES["transfer"], out + kept))
    rows = [source_row(str(i), f"N{i}", **{"備註": note}) for i, note in enumerate(out + kept + ["；".join(ORDINARY)])]
    loaded = silver_book(*write_batches(tmp_path, [rows]), TODAY)
    assert set(loaded.members["row_id"]) == {str(i) for i in range(len(out), len(rows))}
    assert loaded.excluded["reason"].to_list() == ["special"] * len(out)


@pytest.mark.parametrize("check, change, why", [
    (witnesses, {"kin": ROLES["kin"] + ("二等親",)}, "二等親 never decides"),                  # 等親 already covers it
    (witnesses, {"transfer": ROLES["transfer"] + ("母女讓渡",)}, "母女讓渡 never decides"),
    (check_safety, {"special": ROLES["special"] + ("外推",)}, "外推: "),
    (check_progress, {"special": tuple(w for w in ROLES["special"] if w != "親友")}, "親友"),
    (check_progress, {"special": tuple(w for w in ROLES["special"] if w != "親友"),                 # the transfer
                      "kin": ROLES["kin"] + ("親友",)}, "親友"),                                 # exception spreading
], ids=["shadowed-kin", "shadowed-transfer", "ordinary", "dropped", "exception-spreads"])
def test_each_check_catches_a_broken_list(check, change, why):
    with pytest.raises(AssertionError, match=why):
        check({**ROLES, **change})
