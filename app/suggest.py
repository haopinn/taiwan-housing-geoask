"""Questions the program can offer next. Each carries the query fields it sets, so pressing one needs no model call.

Fields a question does not name keep their saved value, as when the user types a follow-up.
"""
from __future__ import annotations

from app.analysis_query import MIN_SAMPLE_N, TYPE_LABELS, TYPE_ORDER

COUNT = 3
NEEDS_NEARBY = ("vs_district", "budget", "total_hist", "age_price")  # say little when few deals are nearby
Offer = tuple[str, dict]  # the question, and the query fields it sets


def _num(value: float) -> str:
    return f"{value:,}".removesuffix(".0")


def estimate(query: dict) -> Offer | None:
    """The user's own property, with a usual value for each detail still missing."""
    floor, total = query["floor"], query["total_floors"]
    if floor is not None and total is not None and floor > total:
        return None  # a question can add a floor but not remove the saved one
    kind = query["kind"] if query["kind"] in ("rent", "presale") else "resale"
    types = query["building_types"]
    known = len(types) == 1 and (kind, types[0]) != ("presale", "apartment")
    fields = {"kind": kind, "analysis": "estimate", "building_types": types if known else ["highrise"],
              "area_ping": 30.0 if query["area_ping"] is None else query["area_ping"],
              "rooms": 3 if query["rooms"] is None else query["rooms"]}
    if kind != "presale":
        fields["age_years"] = 10.0 if query["age_years"] is None else query["age_years"]
    parts = [f"{_num(fields['area_ping'])} 坪",
             *([f"屋齡 {_num(fields['age_years'])} 年"] if kind != "presale" else []),
             f"{fields['rooms']} 房{'預售' if kind == 'presale' else ''}{TYPE_LABELS[fields['building_types'][0]]}"]
    if floor is not None or total is not None:
        parts.append("/".join([f"{floor} 樓"] * (floor is not None) + [f"共 {total} 樓"] * (total is not None)))
    return "、".join(parts) + f"合理{'月租' if kind == 'rent' else '價'}多少？", fields


def _named(query: dict, text: str, fields: dict) -> Offer:
    """Say on the button what the saved conditions would otherwise change without a word."""
    notes = ["成屋買賣"] if fields["kind"] == "resale" != query["kind"] else []
    if "building_types" not in fields and len(query["building_types"]) < len(TYPE_ORDER):
        notes.append("只看" + "、".join(TYPE_LABELS[name] for name in query["building_types"]))
    return text + (f"（{'，'.join(notes)}）" if notes else ""), fields


def candidates(query: dict, status: str | None, result: dict | None) -> dict[str, Offer]:
    """Offers by name, the most useful first. Every one can run as it is: its market is set and nothing is missing."""
    nearby = result["scopes"]["nearby"] if result and query["kind"] == "resale" else None
    found = {
        "vs_district": ("和整個行政區比，這裡貴還是便宜？", {"analysis": "vs_district"}),
        "trend": ("這附近過去五年的房價走勢？", {"analysis": "trend", "months": 60}),
        "estimate": estimate(query),
        "budget": None,
        "by_type": ("公寓、華廈、大樓單價差多少？", {"analysis": "by_type", "building_types": list(TYPE_ORDER)}),
        "total_hist": ("這附近的總價大多落在哪裡？", {"analysis": "total_hist"}),
        "rent": ("這附近最近一年的租金行情如何？", {"kind": "rent", "analysis": "summary", "months": 12}),
        "new_build": ("這附近房價上漲是不是主要來自新成屋？", {"analysis": "new_build"}),
        "age_price": ("屋齡越高，單價差多少？", {"analysis": "age_price"}),
        "summary": ("這附近最近一年的房價和成交量是多少？", {"analysis": "summary", "months": 12}),
    }
    if nearby and nearby["total_median"] is not None:
        amount = max(1, round(nearby["total_median"] / 100)) * 100
        found["budget"] = (f"{amount:,} 萬元以內的成交占多少？", {"analysis": "budget", "budget_wan": float(amount)})
    thin = nearby is not None and nearby["n"] < MIN_SAMPLE_N
    offers = {name: _named(query, offer[0], {"kind": "resale", **offer[1]}) for name, offer in found.items()
              if offer is not None and not (thin and name in NEEDS_NEARBY)}

    def current(name: str) -> bool:
        fields = offers[name][1]
        return (fields["kind"], fields["analysis"]) == (query["kind"], query["analysis"])

    # First the question that is missing something, then the others about the same market.
    order = sorted(offers, key=lambda name: (status == "clarify" and not current(name), offers[name][1]["kind"] != query["kind"]))
    return {name: offers[name] for name in order if status != "answered" or not current(name)}
