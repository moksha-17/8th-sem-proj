import streamlit as st
from learning import daily_schedule, load_data, make_plan

st.set_page_config(page_title="Student Learning Recommender", layout="wide")
st.title("Student Learning Recommender")
st.caption("Topic-level academic improvement plan based on your own proficiency, goals and available time.")
topics, resources = load_data()
by_id = {t["id"]: t for t in topics}
goals = st.multiselect("Learning goals", list(by_id), format_func=lambda k: by_id[k]["title"])
interest = st.text_input("Interests or exam topics")
budget = st.number_input("Total available study hours before deadline", min_value=0., max_value=1000., value=12., step=.25)
days = st.number_input("Days until exam or deadline", min_value=1, max_value=365, value=7)
target = st.slider("Target proficiency (%)", 50, 100, 80)
with st.expander("Individual goal deadlines (optional)"):
    deadlines = {g: st.number_input(by_id[g]["title"] + " — due day", min_value=1, max_value=days, value=days, key="deadline_" + g + "_" + str(days)) for g in goals}
with st.expander("Topic proficiency — use quiz or exam scores where possible", expanded=True):
    scores = {}
    for t in topics:
        v = st.number_input(t["title"] + " (%) — -1 means not assessed", min_value=-1, max_value=100, value=-1, key=t["id"])
        scores[t["id"]] = None if v == -1 else v
use_semantic = st.checkbox("Use optional locally installed sentence embedding model")
model_path = st.text_input("Local model directory") if use_semantic else ""
if st.button("Generate study plan", type="primary"):
    if not goals:
        st.warning("Select at least one learning goal.")
        st.stop()
    semantic = None
    if use_semantic:
        if not model_path:
            st.error("Enter a local model directory.")
            st.stop()
        try:
            from semantic import semantic_scores
            semantic = semantic_scores(topics, interest or " ".join(by_id[g]["title"] for g in goals), model_path)
        except Exception:
            st.error("Unable to load the optional local model. Disable semantic mode to use lexical recommendations.")
            st.stop()
    plan = make_plan(topics, goals, scores, budget, days, interest, target, semantic, goal_deadlines=deadlines)
    a, b, c = st.columns(3)
    a.metric("Estimated study hours", plan["estimated_hours"])
    b.metric("Allocated hours", plan["allocated_hours"])
    c.metric("Unallocated hours", round(plan["unused_hours"], 2))
    st.dataframe(plan["topics"], use_container_width=True, hide_index=True)
    st.subheader("Daily study schedule")
    sessions = daily_schedule(plan, days)
    if sessions:
        st.dataframe(sessions, use_container_width=True, hide_index=True)
        if any(s['Late'] for s in sessions):
            st.warning('Some scheduled sessions fall after their goal deadlines. Increase available hours, revise goals, or adjust the plan.')
    else:
        st.info("No study sessions were allocated.")
    st.caption("Effort and priority are heuristic planning estimates, not validated predictions. Planned prerequisites are not completed until you study and reassess them.")
    for d in plan["topics"]:
        if d["status"] == "mastered":
            continue
        with st.expander(d["title"] + " — " + d["status"]):
            st.write(d["reason"])
            for r in resources:
                if r["topic"] == d["id"]:
                    st.link_button(r["title"] + " (" + r["format"] + ")", r["url"])
    st.info("Resource availability and fees may change. The catalog is a curated starter list, not an exhaustive or live provider search.")
