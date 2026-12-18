"""Ticket triage, grounded answers and viewer-specific access control."""

import re
import sys
import time

from .retrieval import classify_module, extract_codes, ticket_text, tokens

MODEL = "local-tfidf-rules"

REQUEST = re.compile(
    r"\b(?:training|train (?:our|the|new|my)|workshop|demonstration|demo|"
    r"licen[cs]e renewal|renewal price|subscription price|pricing (?:quote|request)|commercial quote|"
    r"data migration|data move|migrate (?:data|records)|"
    r"(?:build|develop|create|design|add|implement|make|want|need|request)\b.{0,45}"
    r"\b(?:new (?:[\w-]+\s+){0,3}(?:report|screen|dashboard|feature|module|integration|workflow|portal)|"
    r"custom (?:report|dashboard|feature)|enhancement|integration)|"
    r"no (?:connection|integration) yet|"
    r"vpn|wi-fi|wifi|hardware|scanner.{0,40}(?:text editor|keyboard|outside)|"
    r"(?:new|additional) feature request)\b", re.I)
TECHNICAL = re.compile(
    r"\b(?:database (?:lock|deadlock|corruption|error)|deadlock|stack trace|stacktrace|"
    r"null pointer|segmentation fault|server (?:crash|error|down)|"
    r"(?:http|status)\s*50[0234]|service (?:is |has )?(?:stopped|crashed)|"
    r"worker (?:is |has )?(?:stopped|crashed)|hotfix|code patch)\b", re.I)
GENERIC = set("""
    not no wrong work fail cannot stop slow error message fix sort broken
    missing urgent report total number amount entry upload download list
    stuck open save send move issue order bill pay stock bank buying sales
    report attendance leave credit reminder count document portal data
    site module account screen invoice delivery goods form cant continue
    check right problem sitting recent salary receipt
""".split())
MISSING_DETAILS = re.compile(
    r"\b(?:don['’]?t (?:have|know|remember)|do not (?:have|know|remember)|"
    r"no (?:sample|example|screenshot|log|reproduction|details|reference)(?:\b|s\b)|"
    r"(?:cannot|can['’]?t) (?:provide|confirm|remember)|not sure (?:which|what|whether)|"
    r"still deciding|details (?:are )?(?:unknown|unavailable)|"
    r"(?:sample|screenshot|logs?) (?:is |are )?not available)\b", re.I)


def ticket_clarity(text, manual):
    if MISSING_DETAILS.search(text):
        return False
    words = set(tokens(text))
    specific = words - GENERIC
    if manual and len(words) >= 3:
        return True
    # A code alone may identify the area, but rarely establishes its actual cause.
    numbers = re.findall(r"\b\d+(?:\.\d+)*\b", re.sub(
        r"\b[A-Z]{2,5}(?:-[A-Z]+)*-\d{2,5}\b", "", text, flags=re.I))
    if len(words) >= 4 and len(specific) >= 2:
        return True
    if extract_codes(text) and len(words) >= 4 and specific:
        return True
    return bool(numbers and len(words) >= 3 and specific)


def clarification(module, text="", manual=False):
    if manual:
        return {
            "is_clear": False,
            "missing_information": ["request scope", "intended users or participants",
                                    "requirements and preferred schedule"],
            "suggested_rewrite": ("We need [requested work] for [users or participants]. "
                                  "Our requirements are [details] and our preferred timing is [date]."),
        }
    missing = ["affected screen or process", "steps to reproduce and expected result"]
    if not extract_codes(text):
        missing.append("exact error message or unexpected result")
    if re.search(r"\b(?:upload|import|export|file|sample)\b", text, re.I):
        missing.append("redacted sample file or example of the affected data")
    if re.search(r"\b(?:log|clock|job|run|status)\w*\b", text, re.I):
        missing.append("current process status and relevant diagnostic details")
    identifiers = {
        "finance": "bill, transaction or reporting period",
        "inventory": "item, store and affected document or batch",
        "sales": "customer and order or delivery number",
        "procurement": "supplier and purchase document number",
        "hr_payroll": "affected employee reference and pay or attendance period",
    }
    missing.append(identifiers.get(module, "affected record or reference number"))
    rewrite = ("In [module/screen], when I [action and affected reference], I expect "
               "[expected result] but get [actual result or exact error]. It began "
               "[time or recent change]. Steps to reproduce: [steps].")
    return {"is_clear": False, "missing_information": missing, "suggested_rewrite": rewrite}


def public_solution(summary, steps=(), audience="client"):
    return {"summary": summary, "steps": list(steps), "audience": audience}


def technical_notice():
    return public_solution("The issue has been escalated to the technical team.",
                           ["Wait for confirmation from the technical team before retrying."])


def evidence_is_relevant(match):
    return match.exact_code or (match.score >= 0.26 and match.shared_terms >= 2) or (
        match.score >= 0.22 and match.shared_terms >= 3)


def supports_answer(match):
    return (not match.source.technical and not match.source.manual and
            (match.exact_code or (match.score >= 0.32 and match.shared_terms >= 3) or
             (match.source.source_type == "module_note" and not match.source.needs_context
              and match.score >= 0.28 and match.shared_terms >= 4)))


def additional_guidance(primary, candidates, text, module):
    """Find a distinct, independently supported non-technical symptom."""
    query_terms = set(tokens(text))
    covered = query_terms & set(tokens(primary.source.symptom + " " + primary.source.context))
    results = []
    for match in candidates:
        if (match == primary or match.source.module != module or
                not supports_answer(match) or match.score < 0.34 or
                match.source.needs_context or match.shared_terms < 3):
            continue
        matched = query_terms & set(tokens(match.source.symptom))
        if len(matched - covered) >= 2 and matched - covered - GENERIC:
            results.append(match)
            covered.update(matched)
        if len(results) == 2:
            break
    return results


def citations(matches):
    result = []
    seen = set()
    for match in matches:
        source = match.source
        if source.id not in seen:
            # Source identifiers alone are safe, even for a developer-only case.
            result.append({"id": source.id, "source_type": source.source_type,
                           "relevance": round(match.score, 4)})
            seen.add(source.id)
    return result


def telemetry(start):
    return {"latency_ms": round((time.perf_counter() - start) * 1000, 3),
            "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model": MODEL}


class Assistant:
    def __init__(self, knowledge):
        self.knowledge = knowledge

    def predict(self, ticket):
        start = time.perf_counter()
        try:
            prediction = self.analyse(ticket)
        except Exception as error:
            # Keep the per-ticket contract even if a particular analysis fails.
            print(f"Ticket analysis failed ({type(error).__name__}); routed to human review.",
                  file=sys.stderr)
            prediction = {
                "ticket_id": str(ticket.get("ticket_id", "")),
                "solvable_by_ai": {"value": False, "confidence": 0.0,
                                   "reason": "Analysis failed; human review is required."},
                "clarity": clarification("other"),
                "classification": {"module": "other"},
                "requires_technical_team": False, "visibility": "manual",
                "solution": None, "technical_solution": None,
                "citations": [], "similar_ticket_ids": [], "confidence": 0.0,
            }
        prediction["telemetry"] = telemetry(start)
        return prediction

    def analyse(self, ticket):
        if not all(isinstance(ticket.get(field), str)
                   for field in ("ticket_id", "subject", "description")):
            raise ValueError("Ticket ID, subject and description are required.")
        text = ticket_text(ticket)
        module = classify_module(text, ticket.get("module"))
        matches = self.knowledge.search(text, module)
        # A long description may contain several independent symptoms. Shorter
        # queries can recover a specific module-note rule diluted by other issues.
        passages = re.split(r"(?<=[.!?])\s+|;\s*", ticket["description"])
        matched = {(item.source.id, item.source.symptom): item for item in matches}
        if len(passages) > 1:
            for passage in passages:
                if len(set(tokens(passage))) < 4:
                    continue
                for match in self.knowledge.search(passage, module, limit=3):
                    if (match.source.module != module or match.source.source_type != "module_note"
                            or match.source.needs_context or match.score < 0.42
                            or match.shared_terms < 3):
                        continue
                    key = (match.source.id, match.source.symptom)
                    if key not in matched or match.score > matched[key].score:
                        matched[key] = match
        matches = sorted(matched.values(), key=lambda item: -item.score)
        relevant = [match for match in matches if evidence_is_relevant(match)]
        best = next(iter(relevant), None)
        # Out-of-scope cases are recognized by request intent or close historical examples.
        manual = bool(REQUEST.search(text)) or bool(
            best and best.source.manual and best.score >= 0.43)
        if manual and not re.search(
                r"\b(?:customers?|sales|stock|inventory|finance|accounting|payroll|"
                r"procurement|purchase|supplier|employee pay|attendance)\b", text, re.I):
            module = "other"
        elif not manual and best and best.score >= 0.31 and best.shared_terms >= 3 and not extract_codes(text):
            module = best.source.module

        clear = ticket_clarity(text, manual)
        clarity = ({"is_clear": True, "missing_information": [], "suggested_rewrite": None}
                   if clear else clarification(module, text, manual))
        candidates = [match for match in relevant if match.source.manual == manual]
        best = next(iter(candidates), None)

        # A shared code can have both functional and developer resolutions.
        # Only the best-supported developer case, or an explicit failure signal,
        # triggers developer routing.
        explicit_technical = bool(TECHNICAL.search(text))
        technical = not manual and (
            explicit_technical or bool(best and best.source.technical and
                                       (best.exact_code or (clear and best.score >= 0.46))))
        visibility = "manual" if manual else ("technical_restricted" if technical else "direct")
        private = None
        used = []
        confidence = 0.15 if not clear else 0.2

        if manual:
            solution = None
            if best and best.source.manual and best.score >= 0.4:
                used.append(best)
            confidence = 0.85 if clear else 0.5
            reason = "This request needs a person to arrange or assess the work."
        elif technical:
            solution = technical_notice()
            reason = "An ERP support problem has indications of a technical failure."
            developer_match = next((match for match in candidates if match.source.technical and
                                    (match.exact_code or match.score >= 0.46)), None)
            if developer_match:
                used.append(developer_match)
            if clear and developer_match:
                source = developer_match.source
                private = {
                    "root_cause_hypothesis": "Historical candidate cause: " + source.context,
                    "fix_steps": [
                        "Confirm the historical cause and applicability to this environment.",
                        source.answer, *source.steps,
                    ],
                }
                confidence = self.answer_confidence(developer_match, candidates)
            else:
                private = {"root_cause_hypothesis": "Unconfirmed; there is insufficient evidence.",
                           "fix_steps": ["Collect diagnostic details and investigate before changing the system."]}
        else:
            reason = "This appears to be an ERP support question."
            if not clear:
                solution = public_solution(
                    "The available description is insufficient to identify a reliable fix.",
                    ["Provide the missing information so support can investigate."])
                if best:
                    used.append(best)
            elif best and supports_answer(best):
                source = best.source
                used.append(best)
                if source.needs_context and source.source_type == "module_note":
                    solution = public_solution(
                        "The module notes provide related guidance, but a specific fix is unconfirmed.",
                        [source.answer, "Ask support to confirm the cause before making changes."])
                    confidence = min(0.4, self.answer_confidence(best, candidates))
                else:
                    solution = public_solution(
                        "Possible resolution from " + source.id + ". Confirm it applies before proceeding. "
                        + source.answer,
                        source.steps, "client" if source.source_type == "module_note" else "support")
                    confidence = self.answer_confidence(best, candidates)
            else:
                solution = public_solution(
                    "No sufficiently relevant knowledge-base solution was found.",
                    ["Ask support to investigate the issue before making changes."])

        if clear and used and not manual and solution:
            for match in additional_guidance(used[0], candidates, text, module):
                solution["steps"].append("Additional related guidance from " + match.source.id +
                                         ": " + match.source.answer)
                used.append(match)
                confidence = min(confidence, self.answer_confidence(match, candidates))

        return {
            "ticket_id": ticket["ticket_id"],
            "solvable_by_ai": {"value": not manual, "confidence": 0.88 if manual else 0.8,
                               "reason": reason},
            "clarity": clarity,
            "classification": {"module": module},
            "requires_technical_team": technical,
            "visibility": visibility,
            "solution": solution,
            "technical_solution": private,
            "citations": citations(used),
            "similar_ticket_ids": list(dict.fromkeys(match.source.id for match in relevant
                                       if match.source.source_type == "ticket"))[:5],
            "confidence": round(confidence, 4),
        }

    @staticmethod
    def answer_confidence(match, candidates):
        # Estimate reliability from retrieval strength and competing diagnoses.
        competing = next((item for item in candidates if item.source.id != match.source.id
                          or item.source.symptom != match.source.symptom), None)
        margin = max(0, match.score - competing.score) if competing else match.score
        confidence = 0.2 + 0.65 * match.score + 0.15 * margin
        if match.source.needs_context:
            confidence *= 0.85
        return min(0.95, confidence)


def view_prediction(prediction, role, user=None, assigned_to=None):
    """Construct a view from an allowlist; private data requires explicit assignment."""
    if role not in {"client", "support", "functional", "developer"}:
        raise ValueError("Invalid viewer role")
    result = {key: prediction[key] for key in (
        "ticket_id", "solvable_by_ai", "clarity", "classification",
        "requires_technical_team", "visibility", "solution", "confidence",
    )}
    assigned = (role == "developer" and bool(user and user.strip()) and
                bool(assigned_to and assigned_to.strip()) and user == assigned_to)
    if assigned:
        result["technical_solution"] = prediction["technical_solution"]
    if prediction["requires_technical_team"] and not assigned:
        # The prediction's public solution is built solely from neutral notices and
        # non-technical sources. The developer-only repair remains a separate field.
        result["solution"] = dict(prediction["solution"])
        if role != "client":
            result["solution"]["summary"] = (
                "A technical issue needs investigation by the assigned developer.")
    # IDs and relevance are public metadata; never expose quotes, debug or source content.
    result["citations"] = [{key: citation[key] for key in ("id", "source_type", "relevance")
                            if key in citation} for citation in prediction["citations"]]
    return result
