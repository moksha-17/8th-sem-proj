"""Starter diagnostic questions and topic-level scoring."""

QUESTIONS = {
    "python": (
        ("What does list(range(3)) return?", ("[0, 1, 2]", "[1, 2, 3]", "[0, 1, 2, 3]"), 0),
        ("What does len([4, 4, 9]) return?", ("2", "3", "9"), 1),
    ),
    "sql": (
        ("Which join keeps all rows from the left table?", ("INNER JOIN", "CROSS JOIN", "LEFT JOIN"), 2),
        ("Which clause filters groups after aggregation?", ("HAVING", "WHERE", "ORDER BY"), 0),
    ),
    "statistics": (
        ("What is the median of 1, 3, 20?", ("8", "3", "20"), 1),
        ("What is the probability of two heads in two independent fair tosses?", ("1/2", "3/4", "1/4"), 2),
    ),
    "ml": (
        ("Which data should tune model hyperparameters?", ("Validation set", "Final test set", "Unlabeled production logs"), 0),
        ("Which task predicts a continuous house price?", ("Classification", "Regression", "Clustering"), 1),
    ),
}


def diagnostic_score(topic, answers):
    """Return a percentage only after all questions for a topic are answered."""
    questions = QUESTIONS[topic]
    if len(answers) != len(questions) or any(answer is None for answer in answers):
        return None
    correct = sum(answer == question[2] for answer, question in zip(answers, questions))
    return 100 * correct / len(questions)
