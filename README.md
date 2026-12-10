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

The original lexical baseline found a relevant topic first on 12 of 18
developer-labeled queries. After expanding the topic vocabulary using the
observed misses, it found a relevant topic first on all 18 tuning queries.

Run `python evaluate_ranking.py --cases data/ranking_challenge_cases.json`
for six separately written paraphrases. With the optional dependencies
installed, pass `--model /path/to/all-MiniLM-L6-v2` to reproduce the comparison
using a local copy of [all-MiniLM-L6-v2 at revision 1110a24](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).

| Mode | First on 18 tuning queries | First on 6 paraphrases | Top 3 on 6 paraphrases |
|---|---:|---:|---:|
| TF-IDF | 18/18 | 1/6 | 1/6 |
| Semantic | 18/18 | 5/6 | 6/6 |
| Hybrid | 18/18 | 5/6 | 6/6 |

Both query sets are small and developer-authored. These scores measure topic
retrieval on those queries only. The measured semantic and hybrid results
were tied.

## Demo walkthrough

1. Choose SQL as your learning goal, a three-day deadline, and a two-hour budget.
2. Take the SQL diagnostic. Answer one question correctly to record 50%.
3. Set daily availability to 0, 0.5, and 1.25 hours, then generate the plan.
4. Show the diagnostic score and topic gap, the 30- and 75-minute sessions
   on days 2 and 3, and the suggested resources. Download the timetable as CSV.

The last generated plan stays visible during the current session. When inputs
change, regenerate the plan before using the previous timetable. The CSV
contains day numbers, topic names, and minutes.

## Next development

- Per-subject exams and deadlines, broader diagnostic coverage and topic-level evidence.
- Learning preferences, feedback and local persistence.
- Larger vetted topic/resource catalog, resource format and duration ranking.
- Independent relevance judgments and collaborative filtering when interaction data exists.
- Flask/API and authentication track, browser testing, semantic-model testing and dependency lock.
- No validated accuracy, external adoption or production readiness is claimed.

MIT code license; third-party linked resources retain their own rights.
