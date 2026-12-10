import csv
from io import StringIO

import streamlit as st
from diagnostic import QUESTIONS, diagnostic_score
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
daily_limits = None
if st.checkbox("Set a different study limit for each day"):
    daily_blocks, extra_days = divmod(round(budget * 4), days)
    with st.expander("Daily availability", expanded=True):
        daily_limits = [
            round(st.number_input(
                f"Day {day} available hours", min_value=0., max_value=24.,
                value=min(24., (daily_blocks + (day <= extra_days)) / 4),
                step=.25, key=f"availability-{day}",
            ) * 4)
            for day in range(1, days + 1)
        ]
    budget = min(budget, sum(daily_limits) / 4)
    st.caption(f"Usable study budget: {budget:g} hours. Set a day to zero to skip it.")
target = st.slider("Target proficiency (%)", 50, 100, 80)
with st.expander("Quick diagnostic"):
    topic = st.selectbox("Diagnostic topic", list(QUESTIONS), format_func=lambda key: by_id[key]["title"])
    questions = QUESTIONS[topic]
    with st.form(key=f"diagnostic-{topic}"):
        answers = [
            st.radio(prompt, range(len(options)), index=None, format_func=options.__getitem__)
            for prompt, options, _ in questions
        ]
        submitted = st.form_submit_button("Score diagnostic")
    diagnostic_scores = st.session_state.setdefault("diagnostic_scores", {})
    if submitted:
        score = diagnostic_score(topic, answers)
        if score is None:
            st.warning("Answer both questions to record a new score.")
        else:
            diagnostic_scores[topic] = score
            for index, ((prompt, options, correct), answer) in enumerate(zip(questions, answers), 1):
                if answer != correct:
                    st.write(f"Question {index} · {prompt} Correct answer: {options[correct]}")
    if topic in diagnostic_scores:
        st.write(f"Recorded diagnostic score: {diagnostic_scores[topic]:.0f}%")
    st.caption("Two questions per topic give a rough estimate. Enter a manual score below to override it.")

with st.expander("Topic proficiency — use quiz or exam scores where possible", expanded=True):
    scores = {}
    for t in topics:
        v = st.number_input(t["title"] + " (%) — -1 uses the diagnostic if available", min_value=-1, max_value=100, value=-1, key=t["id"])
        scores[t["id"]] = st.session_state.get("diagnostic_scores", {}).get(t["id"]) if v == -1 else v
use_semantic = st.checkbox("Use optional locally installed sentence embedding model")
model_path = st.text_input("Local model directory") if use_semantic else ""
inputs = (goals, scores, budget, days, interest, target, daily_limits, use_semantic, model_path)
if st.button("Generate study plan", type="primary"):
    st.session_state.pop("generated_plan", None)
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
    plan = make_plan(topics, goals, scores, budget, days, interest, target, semantic)
    sessions = daily_schedule(plan, days, daily_limits)
    st.session_state["generated_plan"] = (inputs, plan, sessions)

if "generated_plan" in st.session_state:
    previous_inputs, plan, sessions = st.session_state["generated_plan"]
    if inputs != previous_inputs:
        st.info("Your inputs have changed. Generate again to update the displayed plan.")
    a, b, c = st.columns(3)
    a.metric("Estimated study hours", plan["estimated_hours"])
    b.metric("Allocated hours", plan["allocated_hours"])
    c.metric("Unallocated hours", round(plan["unused_hours"], 2))
    st.dataframe(plan["topics"], use_container_width=True, hide_index=True)
    st.subheader("Daily study schedule")
    if sessions:
        st.dataframe(sessions, use_container_width=True, hide_index=True)
        schedule_csv = StringIO(newline="")
        writer = csv.DictWriter(schedule_csv, fieldnames=["Day", "Topic", "Minutes"])
        writer.writeheader()
        writer.writerows(sessions)
        st.download_button(
            "Download schedule CSV",
            schedule_csv.getvalue(),
            file_name="study-schedule.csv",
            mime="text/csv",
        )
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
