"""Transparent student study planning; no external API required."""
import json
import math
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).parent / "data"


def load_data():
    topics = json.loads((DATA / "topics.json").read_text(encoding="utf-8"))
    resources = json.loads((DATA / "resources.json").read_text(encoding="utf-8"))
    validate_topics(topics)
    if any(r["topic"] not in {t["id"] for t in topics} for r in resources):
        raise ValueError("Resource refers to an unknown topic")
    return topics, resources


def validate_topics(topics):
    index = {t["id"]: t for t in topics}
    if len(index) != len(topics):
        raise ValueError("Duplicate topic IDs")
    visiting, done = set(), set()
    def visit(key):
        if key in visiting:
            raise ValueError("Prerequisite cycle")
        if key in done:
            return
        if key not in index:
            raise ValueError("Unknown prerequisite: " + key)
        visiting.add(key)
        topic = index[key]
        if not math.isfinite(topic["hours"]) or topic["hours"] <= 0:
            raise ValueError("Invalid baseline hours")
        for parent in topic["prerequisites"]:
            visit(parent)
        visiting.remove(key)
        done.add(key)
    for key in index:
        visit(key)
    return index


def relevance(topics, query, semantic=None):
    """Lexical cosine, optionally blended with externally computed semantic scores."""
    if not topics:
        return {}
    texts = [t["title"] + " " + t["keywords"] for t in topics]
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(texts)
    lexical = cosine_similarity(vectorizer.transform([query]), vectors).ravel()
    scores = {}
    for t, value in zip(topics, lexical):
        value = float(value)
        if semantic is not None and t["id"] in semantic:
            s = float(semantic[t["id"]])
            if not math.isfinite(s):
                raise ValueError("Invalid semantic similarity")
            value = .5 * value + .5 * min(1., max(0., s))
        scores[t["id"]] = value
    return scores


def make_plan(topics, goals, proficiency, budget_hours, deadline_days, interest="", target=80, semantic=None, goal_deadlines=None):
    """Estimate gaps from supplied scores; allocate 15-minute blocks in dependency order.

    Unassessed topics are flagged and cannot be treated as mastered. A downstream
    topic is deferred if prerequisite effort cannot fit the available budget.
    """
    index = validate_topics(topics)
    if not math.isfinite(budget_hours) or budget_hours < 0:
        raise ValueError("Budget must be non-negative and finite")
    if not math.isfinite(deadline_days) or deadline_days <= 0 or not 0 < target <= 100:
        raise ValueError("Invalid deadline or mastery target")
    if not goals or any(g not in index for g in goals):
        raise ValueError("Choose at least one valid goal")
    for value in proficiency.values():
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 100):
            raise ValueError("Proficiency must be between 0 and 100")
    deadlines = {}
    goal_deadlines = goal_deadlines or {}
    for key, day in goal_deadlines.items():
        if key not in goals or type(day) is not int or not 1 <= day <= deadline_days:
            raise ValueError("Goal deadline must be an integer within the planning horizon")
    def include(key, day):
        if key in deadlines and deadlines[key] <= day:
            return
        deadlines[key] = day
        for parent in index[key]["prerequisites"]:
            include(parent, day)
    for goal in goals:
        include(goal, goal_deadlines.get(goal, deadline_days))
    needed = set(deadlines)
    scores = relevance(topics, interest, semantic)
    details = {}
    for key in needed:
        t = index[key]
        known = proficiency.get(key)
        gap = max(0, target - (known if known is not None else 0)) / target
        effort = math.ceil(t["hours"] * gap * 4) if gap else 0
        # Explicit heuristic, not a learned or validated time prediction.
        urgency = min(1., 7. / deadlines[key])
        priority = .55 * gap + .20 * scores[key] + .15 * urgency + .10 * (key in goals)
        details[key] = {"id": key, "title": t["title"], "subject": t["subject"],
                        "score": known, "gap": gap, "estimated_hours": effort / 4,
                        "priority": priority, "deadline_day": deadlines[key], "allocated_hours": 0.,
                        "status": "mastered" if not effort else "pending",
                        "reason": "Unassessed; confirm with a diagnostic" if known is None else "Gap from supplied score"}
    remaining = int(math.floor(budget_hours * 4 + 1e-9))
    completed = {k for k, d in details.items() if d["status"] == "mastered"}
    pending = needed - completed
    ordered = [details[k] for k in sorted(completed)]
    while pending:
        ready = [k for k in pending if set(index[k]["prerequisites"]) <= completed]
        if not ready:
            break
        key = min(ready, key=lambda k: (deadlines[k], -details[k]["priority"], k))
        pending.remove(key)
        d = details[key]
        requested = round(d["estimated_hours"] * 4)
        allocated = min(requested, remaining)
        remaining -= allocated
        d["allocated_hours"] = allocated / 4
        if allocated == requested:
            d["status"] = "planned"
            completed.add(key)
        elif allocated:
            d["status"] = "partial"
        else:
            d["status"] = "budget-limited"
        ordered.append(d)
    for key in sorted(pending, key=lambda k: (-details[k]["priority"], k)):
        details[key]["status"] = "prerequisite-blocked"
        ordered.append(details[key])
    return {"topics": ordered, "estimated_hours": sum(d["estimated_hours"] for d in ordered),
            "allocated_hours": sum(d["allocated_hours"] for d in ordered),
            "unused_hours": budget_hours - sum(d["allocated_hours"] for d in ordered)}


def daily_schedule(plan, days):
    """Spread allocated quarter-hour blocks across days in prerequisite order."""
    if type(days) is not int or days <= 0:
        raise ValueError("Days must be a positive integer")
    blocks = sum(round(topic["allocated_hours"] * 4) for topic in plan["topics"])
    daily_blocks, extra_days = divmod(blocks, days)
    sessions = []
    day = 1
    remaining_today = daily_blocks + (day <= extra_days)
    for topic in plan["topics"]:
        remaining_topic = round(topic["allocated_hours"] * 4)
        while remaining_topic:
            if not remaining_today:
                day += 1
                remaining_today = daily_blocks + (day <= extra_days)
            session = min(remaining_today, remaining_topic)
            sessions.append({"Day": day, "Topic": topic["title"], "Minutes": session * 15, "Deadline day": topic.get("deadline_day", days), "Late": day > topic.get("deadline_day", days)})
            remaining_today -= session
            remaining_topic -= session
    return sessions
