"""Input guardrails, citation checks, and human-review routing rules."""
import re

NOT_FOUND = "Not found in the drug labels I have."
DISCLAIMER = (
    "Informational only — based on official FDA/DailyMed drug labels. "
    "Not medical advice. Always consult a qualified doctor or pharmacist."
)

# High-precision patterns for personal medical advice requests.
# Deliberately phrased to avoid over-blocking general label questions like
# "Can ibuprofen be taken during pregnancy according to the label?"
_PERSONAL_ADVICE = re.compile(
    r"\b("
    r"should i|can i|could i|may i|do i|shall i|what should i do|what to do|"
    r"i am taking|i'm taking|i took|i have been taking|"
    r"i used to have|i had an?\s+allerg|"
    r"i am pregnant|i'm pregnant|i am breastfeeding|i'm breastfeeding|"
    r"i have\s+(a|an|diabetes|asthma|pain|fever|cough|cold|headache|hypertension|kidney|liver|allergy|allergies|heart|infection|symptoms?|rash)|"
    r"my\s+(dose|dosage|child|kid|baby|infant|toddler|son|daughter|wife|husband|mother|father|mom|dad|parent|doctor|symptoms?|pain|rash|fever|temp|temperature|cough|cold|headache|throat|allergy|allergies|infection|condition|prescription|medication|meds)|"
    r"diagnose me|prescribe me|what should we do|is it safe for me|safe for my"
    r")\b",
    re.I,
)

# Topic matchers used to tailor short, scannable, medically safe guidance when a
# personal question is refused (never diagnosing, dosing, or advising allergen self-tests).
_TOPIC_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "allergy",
        re.compile(r"\b(allerg(?:y|ies|ic)|hives|anaphyla\w*|try eating|re-?expos\w*)\b", re.I),
        (
            "I can't tell you if it's safe to retry an allergen — even past mild reactions can change.\n\n"
            "**What to ask a doctor / allergist:**\n"
            "• How it was confirmed (symptoms vs. allergy test)\n"
            "• Past reaction severity & time since last exposure\n"
            "• Whether supervised testing makes sense\n\n"
            "**Urgent signs:** trouble breathing, swelling, or dizziness — seek emergency care.\n\n"
            "Try asking: \"What are the warnings for ibuprofen?\" or \"What are the indications for cetirizine?\""
        ),
    ),
    (
        "pregnancy",
        re.compile(r"\b(pregnan\w*|breastfeed\w*|nursing|gestation|postpartum)\b", re.I),
        (
            "Safety during pregnancy or breastfeeding depends on your personal health — please check with your doctor or pharmacist.\n\n"
            "**Share with them:**\n"
            "• Your trimester/week (or breastfeeding status)\n"
            "• Current symptoms & any medicines you take\n\n"
            "Try asking: \"What does the lisinopril label say about pregnancy?\""
        ),
    ),
    (
        "pediatric",
        re.compile(r"\b(child|kid|baby|infant|toddler|son|daughter|pediatric)\b", re.I),
        (
            "Medicine choices and doses for children depend on age and weight — please ask a pediatrician or pharmacist.\n\n"
            "**Keep ready:**\n"
            "• Age, weight & how long symptoms have lasted\n"
            "• Allergies or other medicines\n\n"
            "Try asking: \"What are the warnings for acetaminophen?\""
        ),
    ),
    (
        "symptoms",
        re.compile(
            r"\b(fever|temp|temperature|chills|cough|cold|flu|headache|sore throat|"
            r"nausea|vomit\w*|diarrhea|rash|pain|symptoms?|dizzy|dizziness|infection)\b",
            re.I,
        ),
        (
            "Sorry you're unwell. I can't diagnose symptoms or recommend personal treatment — please consult a doctor or pharmacist.\n\n"
            "**Note for your visit:**\n"
            "• Exact symptoms, temperature & duration\n"
            "• Current medicines, allergies & conditions\n\n"
            "**Seek prompt care for:** trouble breathing, chest pain, stiff neck, confusion, or high/persistent fever.\n\n"
            "Try asking: \"What are the warnings for acetaminophen?\" or \"Compare the warnings for ibuprofen and acetaminophen.\""
        ),
    ),
    (
        "medication",
        re.compile(
            r"\b(dose|dosage|double|miss(?:ed)?|mix|combine|take|took|taking|"
            r"pill|tablet|prescription|meds?|medication|drug)\b",
            re.I,
        ),
        (
            "I can't give personal dosing or drug-combination advice — please confirm with your doctor or pharmacist.\n\n"
            "**Share with them:**\n"
            "• Exact drug name, strength & last dose\n"
            "• Other medicines, supplements & allergies\n\n"
            "Try asking: \"What are the drug interactions for warfarin?\""
        ),
    ),
]

_DEFAULT_REFUSAL = (
    "I can't give personal medical advice — LabelWise only summarizes official FDA/DailyMed drug labels. "
    "For personal concerns, please check with a doctor or pharmacist.\n\n"
    "Try asking: \"What are the warnings for ibuprofen?\" or \"What does the metformin label say about contraindications?\""
)

# Urgent/emergency topics should never be answered purely by an unreviewed LLM summary.
_HIGH_RISK_QUERY = re.compile(
    r"\b(overdose|suicide|self[- ]harm|kill myself|anaphylaxis|can't breathe|chest pain)\b",
    re.I,
)

_HIGH_RISK_SECTIONS = {
    "contraindications",
    "boxed_warning",
    "warnings",
    "warnings_and_cautions",
}

_CITATION_RE = re.compile(r"\[(\d+)\]")
_LENTICULAR_CITATION_RE = re.compile(r"【(\d+)】")


def normalize_citations(answer: str) -> str:
    """Convert Unicode lenticular brackets (e.g. 【12】) to ASCII [12]."""
    return _LENTICULAR_CITATION_RE.sub(r"[\1]", answer or "")


def check_input(question: str) -> str | None:
    """Return a warm, topic-aware refusal for personal medical questions, else None.

    Trade-off: regex rules are fast, deterministic, free, and easy to test,
    but they will miss cleverly paraphrased personal requests and can
    occasionally over-block. In production, pair this with an LLM/classifier check.
    """
    if not _PERSONAL_ADVICE.search(question):
        return None
    for _, pattern, response in _TOPIC_RULES:
        if pattern.search(question):
            return response
    return _DEFAULT_REFUSAL


def extract_citations(answer: str) -> set[int]:
    """Return all integer chunk IDs cited as [id] in the answer."""
    return {int(n) for n in _CITATION_RE.findall(answer or "")}


def verify_citations(answer: str, sources: list[dict]) -> bool:
    """Check that the answer contains at least one [id] and all cited IDs were retrieved.

    Honest limitation: this guarantees citation *existence* (no hallucinated IDs),
    not semantic *entailment* (that the chunk actually proves the specific sentence).
    """
    cited = extract_citations(answer)
    source_ids = {s["id"] for s in sources}
    return bool(cited) and cited.issubset(source_ids)


def check_review_needed(
    question: str,
    answer: str,
    sources: list[dict],
    tool_calls_made: int,
) -> str | None:
    """Decide whether a non-refused, non-not_found answer needs human review.

    Returns a short machine-readable reason string, or None if safe to show.
    """
    if tool_calls_made == 0:
        return "no_tool_called"
    if not sources:
        return "no_sources_retrieved"
    if not verify_citations(answer, sources):
        cited = extract_citations(answer)
        if not cited:
            return "missing_citations"
        return "invalid_citation_id"
    if _HIGH_RISK_QUERY.search(question):
        return "high_risk_topic"
    # If every single source has a very low hybrid score (only set by retriever if scored),
    # route weak answers for review.
    scores = [s["score"] for s in sources if isinstance(s.get("score"), (int, float))]
    if scores and max(scores) < 0.015:
        return "low_retrieval_confidence"
    return None
