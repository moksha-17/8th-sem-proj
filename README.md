# Machine Learning-Based Recommender System for Improving Students' Learning Experiences

A personalized topic-level academic study planner, separate from the course-recommender repository. This early-stage version uses student-entered proficiency scores, learning goals, prerequisites, deadline and study budget to generate an ordered learning plan and suggest resources.

## Run locally

Python 3.11 recommended.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
python -m unittest discover -s tests -v
```

Optional semantic retrieval: install requirements-semantic.txt and select an existing local Sentence Transformers model directory. The app does not download a model automatically. Default lexical mode uses TF-IDF and cosine similarity without credentials.

## Daily availability

Enable **Set a different study limit for each day** to enter daily availability in 15-minute increments. Set zero on days you cannot study. The planner uses the smaller of your total budget and combined daily availability, then fills available days in chronological order while respecting prerequisites. With the setting off, it spreads sessions evenly.

## Quick diagnostic

Answer both questions for any supported topic (Python, SQL, statistics or ML). Completed diagnostics supply an initial topic score for the current session. Enter a manual proficiency score to override it. Unsupported or unanswered topics remain unassessed unless you enter a score. The starter questions cover a small part of each topic and have no validated mastery thresholds.

## Method and limitations

The proficiency gap is the distance from the selected target, divided by the target. Unknown scores are explicitly marked unassessed and conservatively budgeted as a full gap. Estimated effort is a curated topic baseline multiplied by the gap, rounded up to 15 minutes. These are heuristics, not empirically validated effort predictions. Priority blends gap, lexical/optional semantic relevance, a global deadline urgency term and goal membership; urgency is common to all topics in one plan. A prerequisite must be mastered or fully scheduled before a dependent topic is scheduled. With default availability, the schedule spreads allocated 15-minute blocks across the days before the deadline with daily loads differing by at most 15 minutes. Read sessions within each day from top to bottom to preserve prerequisite order. A scheduled topic is not evidence of learning.

The starter catalog has 12 topics and 14 resource links. Links have not been live-verified; users should check provider terms, availability and fees. The project does not host provider content. No personal profile data is persisted. Do not use confidential student records.

## Ranking benchmark

Run `python evaluate_ranking.py` to reproduce the lexical baseline. Add
`--model /path/to/local/model` with the optional semantic dependencies installed
to compare lexical, semantic, and hybrid scores on the same queries.

On the 18 hand-labeled starter queries, lexical ranking found a relevant topic
first for 12 queries (66.7%). Hit@3 and mean reciprocal rank were also 66.7%.
The command lists missed queries for inspection. These results describe topic
retrieval on a small developer-authored set. They do not measure student
learning outcomes, resource quality, or performance on independently labeled queries.

## Next development

- Per-subject exams and deadlines, broader diagnostic coverage and topic-level evidence.
- Learning preferences, feedback and local persistence.
- Larger vetted topic/resource catalog, resource format and duration ranking.
- Independent relevance judgments, real embedding-model results, and collaborative filtering when interaction data exists.
- Flask/API and authentication track, browser testing, semantic-model testing and dependency lock.
- No validated accuracy, external adoption or production readiness is claimed.

MIT code license; third-party linked resources retain their own rights.
