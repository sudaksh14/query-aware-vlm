"""Long-answer task group (plan, evaluation protocol): chain-of-thought ChartQA, MathVista testmini and MMMU val, scored
with rule-based answer extraction (no GPT judge). Loaded through lmms-eval's --include_path; COCO / NoCaps captions use
the stock lmms-eval tasks (coco2017_cap_val, nocaps_val).

Every CoT prompt ends with the same instruction, so one extractor serves all three tasks:
    "Think step by step. Then give the final answer on the last line in the form "Answer: <...>"."
Extraction order: the last \\boxed{...}; else the text after the last "answer is" / "answer:" marker; else the last
non-empty line. `format_ok` (share of responses with an explicit marker or box) is reported per task, because format
following can itself drop at narrow decode widths.

lmms-eval imports are deferred to call time so the extractor can be unit-tested without lmms-eval.
"""
from __future__ import annotations

import ast
import re

COT = "Think step by step. Then give the final answer on the last line in the form \"Answer: {slot}\"."
_MARKER = re.compile(r"(?:final answer|answer)\s*(?:is|:|：)\s*", re.I)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:e-?\d+)?%?|-?\.\d+%?", re.I)
_LETTER = re.compile(r"^\(?([A-Z])(?:\)|\.|:|\s|$)")


def final_answer(text: str) -> tuple[str, bool]:
    """(answer segment, whether an explicit marker or box was found)."""
    t = (text or "").strip()
    boxed = _BOXED.findall(t)
    if boxed:
        return _clean(boxed[-1]), True
    marks = list(_MARKER.finditer(t))
    if marks:
        seg = t[marks[-1].end():].strip().split("\n")[0]
        return _clean(seg), True
    lines = [ln for ln in t.split("\n") if ln.strip()]
    return _clean(lines[-1] if lines else ""), False


def _clean(seg: str) -> str:
    seg = seg.strip().strip("*`\"' ").strip()
    seg = re.sub(r"^\$+|\$+$", "", seg).strip()
    return seg.rstrip(".").strip()


def last_number(seg: str) -> str | None:
    nums = _NUM.findall(seg)
    return nums[-1].replace(",", "") if nums else None


# ---------------------------------------------------------------- ChartQA (relaxed accuracy, 5% numeric tolerance)
def _to_float(text: str):
    try:
        text = text.replace(",", "")
        return float(text.rstrip("%")) / 100.0 if text.endswith("%") else float(text)
    except ValueError:
        return None


def relaxed_correctness(prediction: str, target: str, max_relative_change: float = 0.05) -> bool:
    """ChartQA's relaxed accuracy (as lmms-eval's chartqa/utils.py, Qwen-VL's evaluate_vqa.py)."""
    p, t = _to_float(prediction), _to_float(target)
    if p is not None and t:
        return abs(p - t) / abs(t) <= max_relative_change
    return prediction.lower() == target.lower()


def chartqa_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def chartqa_doc_to_text(doc):
    return f"{doc['question']}\n" + COT.format(slot="<a single word or number>")


def chartqa_score(response: str, target: str) -> tuple[float, bool]:
    seg, ok = final_answer(response)
    if _to_float(seg) is None and _to_float(target) is not None:
        num = last_number(seg)  # "42 million" / "about 42" -> 42
        seg = num if num is not None else seg
    return float(relaxed_correctness(seg, target)), ok


def chartqa_process_results(doc, results):
    score, ok = chartqa_score(results[0], doc["answer"])
    out = {"relaxed_overall": score, "format_ok": float(ok)}
    out["relaxed_human_split" if doc["type"] == "human_test" else "relaxed_augmented_split"] = score
    return out


# ---------------------------------------------------------------- MathVista testmini (accuracy, rule-based extraction)
_mv = None


def _mv_eval():
    global _mv
    if _mv is None:
        from lmms_eval.tasks.mathvista.mathvista_evals import MathVistaEvaluator
        _mv = MathVistaEvaluator(api_key=None)  # used only for its rule-based normalise/compare helpers
    return _mv


def mathvista_doc_to_visual(doc):
    return [doc["decoded_image"].convert("RGB")]


def mathvista_doc_to_text(doc):
    # `query` is MathVista's own zero-shot prompt (hint with the answer format, question, lettered choices)
    slot = "<option letter>" if doc["question_type"] == "multi_choice" else "<answer>"
    return f"{doc['query']}\n" + COT.format(slot=slot)


def mathvista_extract(response: str, doc) -> tuple[str, bool]:
    seg, ok = final_answer(response)
    if doc["question_type"] == "multi_choice":
        m = _LETTER.match(seg)
        if m and ord(m.group(1)) - 65 < len(doc["choices"]):
            return m.group(1), ok  # normalise_extracted_answer maps the letter to the choice text
        return seg, ok
    if doc["answer_type"] in ("integer", "float"):
        num = last_number(seg)
        if num is not None:
            return num.rstrip("%"), ok
    return seg, ok


def mathvista_process_results(doc, results):
    ev = _mv_eval()
    extraction, ok = mathvista_extract(results[0], doc)
    try:
        pred = ev.normalize_extracted_answer(extraction, doc["choices"], doc["question_type"], doc["answer_type"],
                                             doc["precision"])
        correct = bool(ev.safe_equal(pred, doc["answer"]))
    except Exception:  # unparsable extraction for a numeric answer
        pred, correct = None, False
    rec = {"question_id": doc["pid"], "question_type": doc["question_type"], "extraction": extraction,
           "prediction": pred, "answer": doc["answer"], "true_false": correct}
    return {"mathvista_acc": rec, "format_ok": float(ok)}


def mathvista_aggregate(results):
    return 100.0 * sum(r["true_false"] for r in results) / max(len(results), 1)


# ---------------------------------------------------------------- MMMU val (MMMU's own parsers, on the extracted segment)
def mmmu_doc_to_text(doc):
    from lmms_eval.tasks.mmmu.utils import parse_options, replace_images_tokens
    q = doc["question"]
    if doc["question_type"] == "multiple-choice":
        q = f"{q}\n{parse_options(ast.literal_eval(doc['options']))}\n" + COT.format(slot="<option letter>")
    else:
        q = f"{q}\n" + COT.format(slot="<answer>")
    return replace_images_tokens(q)


def mmmu_doc_to_visual(doc):
    from lmms_eval.tasks.mmmu.utils import mmmu_doc_to_visual as stock
    return stock(doc)


def mmmu_process_results(doc, results):
    from lmms_eval.tasks.mmmu.utils import (extract_subset_name, get_multi_choice_info, parse_multi_choice_response,
                                            parse_open_response)
    seg, ok = final_answer(results[0])
    text = seg if ok else results[0]  # without a marker, let MMMU's parsers search the whole response
    if doc["question_type"] == "multiple-choice":
        index2ans, all_choices = get_multi_choice_info(ast.literal_eval(doc["options"]))
        parsed = parse_multi_choice_response(text, all_choices, index2ans)
    else:
        parsed = parse_open_response(text)
    rec = {"id": doc["id"], "subdomain": extract_subset_name(doc["id"]), "question_type": doc["question_type"],
           "answer": doc["answer"], "parsed_pred": parsed}
    return {"mmmu_acc": rec, "format_ok": float(ok)}


def mmmu_aggregate(results):
    from lmms_eval.tasks.mmmu.utils import mmmu_aggregate_results
    return mmmu_aggregate_results(results)
