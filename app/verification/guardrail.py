from dataclasses import dataclass, field

from pydantic import ValidationError

from app.schemas import Document, DocumentVerdict, Prediction, TokenUsage
from app.verification.llm_client import ProviderError


@dataclass
class Checked:
    verdict: DocumentVerdict
    usage: TokenUsage = field(default_factory=TokenUsage)
    retried: bool = False
    raw: int = 0
    valid: int = 0


def validate(prediction: Prediction, doc: Document):
    if prediction.doc_id != doc.doc_id:
        raise ValueError(f"Expected doc_id={doc.doc_id}, got {prediction.doc_id}")
    if prediction.label == "NOT_ENOUGH_INFO":
        return []
    if not prediction.evidence_sent_ids:
        raise ValueError(f"{prediction.label} requires at least one evidence sentence")
    for idx in prediction.evidence_sent_ids:
        if not 0 <= idx < len(doc.sentences):
            raise ValueError(
                f"sent_idx={idx} outside [0, {len(doc.sentences)}) for doc_id={doc.doc_id}"
            )
    return [doc.sentences[i] for i in dict.fromkeys(prediction.evidence_sent_ids)]


async def check_document(client, claim, doc: Document, score, retries: int):
    usage = TokenUsage()
    feedback = ""
    raw = valid = 0
    failure = "guardrail"
    for attempt in range(retries + 1):
        try:
            answer = await client.predict(claim, doc, feedback, usage)
            prediction = Prediction.model_validate_json(answer)
            if not attempt:
                raw = len(prediction.evidence_sent_ids)
                valid = sum(
                    prediction.doc_id == doc.doc_id and 0 <= idx < len(doc.sentences)
                    for idx in prediction.evidence_sent_ids
                )
            sentences = validate(prediction, doc)
            result = DocumentVerdict(
                doc_id=doc.doc_id,
                title=doc.title,
                label=prediction.label,
                rerank_score=score,
                rationale=prediction.rationale,
                evidences=sentences,
            )
            return Checked(result, usage, bool(attempt), raw, valid)
        except ValidationError as exc:
            feedback = str(exc.errors(include_url=False, include_input=False))[:1000]
        except ValueError as exc:
            feedback = str(exc)
        except (ProviderError, TimeoutError):
            failure = "system"
            break
    fallback = DocumentVerdict(
        doc_id=doc.doc_id,
        title=doc.title,
        label=None,
        rerank_score=score,
        rationale="Verification unavailable."
        if failure == "system"
        else "Evidence validation failed.",
        evidences=[],
        failure=failure,
    )
    return Checked(fallback, usage, bool(attempt), raw, valid)
