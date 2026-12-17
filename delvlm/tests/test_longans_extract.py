"""Rule-based answer extraction of the long-answer (CoT) task group, delvlm/lmms_tasks/longans_utils.py.
No lmms-eval needed: the MathVista / MMMU scorers it wraps are lmms-eval's own."""
from delvlm.lmms_tasks.longans_utils import chartqa_score, final_answer, last_number, mathvista_extract


def test_marker_last_wins_and_is_cleaned():
    r = "The bars show 12 and 30.\nSo the answer is 18.\nAnswer: **42.**"
    assert final_answer(r) == ("42", True)
    assert final_answer("Final answer: $3.5$") == ("3.5", True)


def test_boxed_beats_marker():
    assert final_answer("Answer: 7, wait, recompute: \\boxed{9}") == ("9", True)


def test_no_marker_falls_back_to_last_line():
    assert final_answer("blue is largest\n\nred\n") == ("red", False)
    assert final_answer("") == ("", False)


def test_last_number():
    assert last_number("about 1,234.5 million") == "1234.5"
    assert last_number("12% then 40%") == "40%"
    assert last_number("none") is None


def test_chartqa_relaxed_and_number_fallback():
    assert chartqa_score("Answer: 42 million", "42") == (1.0, True)
    assert chartqa_score("Answer: 43", "42") == (1.0, True)        # within 5%
    assert chartqa_score("Answer: 50", "42") == (0.0, True)
    assert chartqa_score("Answer: Yes", "yes") == (1.0, True)
    assert chartqa_score("It is 25%", "0.25") == (1.0, False)       # percent, no marker


def test_mathvista_letter_and_number():
    mc = {"question_type": "multi_choice", "answer_type": "text", "choices": ["3", "4", "5"]}
    assert mathvista_extract("... Answer: (B) 4", mc) == ("B", True)
    assert mathvista_extract("... Answer: B. 4", mc) == ("B", True)
    assert mathvista_extract("... Answer: five", mc) == ("five", True)  # Levenshtein match later
    num = {"question_type": "free_form", "answer_type": "float", "choices": None}
    assert mathvista_extract("so x = 2.50 cm\nAnswer: 2.50 cm", num) == ("2.50", True)
