"""LongMemEval judge prompts, verbatim.

Source repo:  https://github.com/xiaowu0162/LongMemEval
File:         src/evaluation/evaluate_qa.py  (get_anscheck_prompt; the string templates below, `{}` slots in the
              order question, correct answer (or rubric / explanation), model response)
Commit:       not pinned in our records (the templates were copied from the paper's public evaluation script)
Licence:      MIT (LongMemEval code and data)
Official judge settings in that script: temperature 0, max_tokens 10, label = "yes" in the lower-cased reply.
Only the model differs in our runs (see evaluation/judges/README.md).
"""
from __future__ import annotations

_GENERIC = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_TEMPORAL = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_UPDATE = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_PREF = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_ABS = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."


def prompt(rec: dict) -> str:
    """The official template for a judge-input record {question, answer, prediction, qtype, abstention}."""
    q, a, h = rec["question"], rec["answer"], rec.get("prediction", "")
    if rec["abstention"]:
        return _ABS.format(q, a, h)
    t = {"temporal-reasoning": _TEMPORAL, "knowledge-update": _UPDATE, "single-session-preference": _PREF}
    return t.get(rec["qtype"], _GENERIC).format(q, a, h)
