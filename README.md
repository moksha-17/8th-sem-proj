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

## Method and limitations

The proficiency gap is the distance from the selected target, divided by the target. Unknown scores are explicitly marked unassessed and conservatively budgeted as a full gap. Estimated effort is a curated topic baseline multiplied by the gap, rounded up to 15 minutes. These are heuristics, not empirically validated effort predictions. Priority blends gap, lexical/optional semantic relevance, per-topic deadline urgency and goal membership. Optional goal deadlines propagate to prerequisites (earliest dependent deadline wins); among ready topics, earliest deadline takes precedence over priority. A prerequisite must be mastered or fully scheduled before a dependent topic is scheduled. The schedule spreads allocated 15-minute blocks across the days before the deadline, with daily loads differing by at most 15 minutes. Read sessions within each day from top to bottom to preserve prerequisite order. A scheduled topic is not evidence of learning.

The starter catalog has 12 topics and 14 resource links. Links have not been live-verified; users should check provider terms, availability and fees. The project does not host provider content. No personal profile data is persisted. Do not use confidential student records.

## Next development

- More detailed exam schedules, diagnostic quizzes and topic-level evidence.
- Day-specific availability, learning preferences, feedback and local persistence.
- Larger vetted topic/resource catalog, resource format and duration ranking.
- Evaluation against labeled relevance judgments, optional BM25 and collaborative filtering when real interaction data exists.
- Flask/API and authentication track, browser testing, semantic-model testing and dependency lock.
- No validated accuracy, external adoption or production readiness is claimed.

MIT code license; third-party linked resources retain their own rights.

## Individual deadlines

Each selected goal may have a separate due day within the planning horizon. The planner prioritizes earlier deadlines while retaining prerequisite order and flags sessions after their due day. The daily schedule is evenly distributed, not an optimized capacity-constrained deadline solver; late flags indicate a need to revise the plan, not proof that no feasible schedule exists.
