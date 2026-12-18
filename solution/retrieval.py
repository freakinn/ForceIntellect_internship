"""Search historical cases and individual pieces of module notes."""

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TICKETS = ROOT / "data/tickets/past_tickets.json"
INDEX_FILE = ROOT / "index/knowledge.json"

MODULES = {
    "finance": "bill invoice accounting ledger journal cash petty voucher expense payment "
               "receipt bank balance finance accountant fiscal period reconciliation tax",
    "inventory": "inventory stock store warehouse batch serial item valuation shelf label "
                 "pallet count tool loan goods transfer reservation",
    "sales": "sales customer delivery credit quote discount salesperson picking packing "
             "einv order dispatch price",
    "procurement": "procurement purchase buying buyer supplier requisition receipt "
                   "catalogue quotation vendor approver purchasing",
    "hr_payroll": "hr payroll pay salary employee worker staff attendance leave payslip "
                  "department badge joining emergency contact",
}
PREFIX_MODULE = {
    "FIN": "finance", "INV": "inventory", "SAL": "sales", "PRC": "procurement",
    "HR": "hr_payroll", "SYS": "other",
}
STOP = set("""
    a an the of to in on at by for with from as is are was were be been being
    i me my we our us you your they their them it its this that these those
    have has had do does did can could would should will shall please pls plz
    help check issue problem urgent today yesterday again since need want
    system page screen thing something stuff there here when after before
    how what why just about so and or then than into through
""".split())
ALIASES = {
    "vendor": "supplier", "suppliers": "supplier", "vendors": "supplier",
    "salary": "pay", "wages": "pay", "salaries": "pay", "payslips": "payslip",
    "staff": "employee", "employees": "employee", "workers": "employee",
    "warehouse": "store", "warehouses": "store", "stores": "store",
    "valuation": "value", "valuations": "value", "quantity": "qty",
    "quantities": "qty", "amounts": "amount", "numbers": "number",
    "cancelled": "cancel", "canceled": "cancel", "cancelling": "cancel",
    "blocked": "block", "blocking": "block", "refuses": "block",
    "failed": "fail", "fails": "fail", "failing": "fail", "failure": "fail",
    "stopped": "stop", "stopping": "stop", "stuck": "stop",
    "incorrect": "wrong", "inaccurate": "wrong", "erroneous": "wrong",
    "blank": "empty", "omitted": "missing", "disappeared": "missing",
    "unable": "cannot", "cant": "cannot", "cannot": "cannot",
    "printed": "print", "printing": "print", "printer": "print",
    "changed": "change", "changes": "change", "updated": "update",
    "approved": "approve", "approval": "approve", "approvals": "approve",
    "posted": "post", "posting": "post", "receiving": "receive",
    "received": "receive", "receipts": "receipt", "returned": "return",
    "saved": "save", "saving": "save", "shows": "show", "showing": "show",
    "working": "work", "worked": "work", "running": "run", "runs": "run",
    "double": "duplicate", "doubled": "duplicate", "twice": "duplicate",
    "correct": "right", "correctly": "right", "outdated": "old",
    "newer": "new", "older": "old", "latest": "new",
    "expired": "expiry", "expiration": "expiry", "expire": "expiry",
    "surplus": "extra", "excess": "extra", "reject": "refuse", "rejected": "refuse",
    "refused": "refuse", "accepts": "accept", "accepted": "accept",
    "rates": "price", "rate": "price", "pricing": "price",
    "voided": "cancel", "void": "cancel", "boxes": "carton", "box": "carton",
    "goods": "item", "items": "item",
    "dated": "date", "dates": "date", "statuses": "status",
    "matches": "match", "matching": "match", "misses": "missing",
    "copies": "copy",
    "departed": "left", "retired": "old", "departing": "leave",
}
CODE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z]+)*-\d{2,5}\b", re.I)


def ticket_text(ticket):
    return " ".join(str(ticket.get(key) or "") for key in
                    ("subject", "description", "attachments_text"))


def tokens(text):
    text = CODE.sub(" ", text)
    text = re.sub(r"\bcan['’]t\b", "cannot", text.lower())
    text = re.sub(r"\b(?:use[ -]by|best[ -]before)(?:[ -](?:date|day))?\b", "expiry", text)
    terms = []
    for word in re.findall(r"[a-z]+", text):
        if word in STOP or len(word) < 2:
            continue
        if word in ALIASES:
            word = ALIASES[word]
        elif len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
            word = word[:-1]
        if word not in STOP:
            terms.append(word)
    return terms


def features(text):
    words = tokens(text)
    counts = Counter(words)
    counts.update("~" + a + " " + b for a, b in zip(words, words[1:]))
    return counts


def char_features(text):
    # Word-local character trigrams tolerate spelling variations.
    counts = Counter()
    for word in tokens(text):
        padded = "^" + word + "$"
        counts.update(padded[i:i + 3] for i in range(len(padded) - 2))
    return counts


def extract_codes(text):
    return set(match.upper() for match in CODE.findall(text))


def acceptance_intent(text):
    """Differentiate a business decision to accept goods from a refusal."""
    if re.search(r"\b(?:not accept|reject (?:the|any|extra|goods)|buyer refuses|"
                 r"return (?:the )?extra|refuse (?:the )?extra|sent (?:away|back))\b",
                 text, re.I):
        return -1
    if re.search(r"\b(?:should be accepted|accept (?:all|the extra)|"
                 r"wants? to keep|wanted to keep)\b", text, re.I):
        return 1
    return 0


def classify_module(text, hint=None):
    codes = {PREFIX_MODULE.get(code.split("-")[0]) for code in extract_codes(text)}
    codes.discard(None)
    if len(codes) == 1:
        return next(iter(codes))
    words = set(tokens(text))
    scores = {module: len(words & set(tokens(vocabulary)))
              for module, vocabulary in MODULES.items()}
    # Distinctive multiword phrases disambiguate overlapping business flows.
    phrases = {
        "finance": ("cash book", "petty cash", "supplier bill", "bank matching", "month close",
                    "trial balance", "expense claim", "account history", "bank upload"),
        "inventory": ("stock value", "stock count", "tool loan", "goods issue", "free stock",
                      "quality hold", "shelf label"),
        "sales": ("sales order", "customer bill", "government number", "customer copy",
                  "delivery address", "credit limit", "price list"),
        "procurement": ("purchase order", "quote request", "supplier catalogue", "goods receipt",
                        "supplier record", "supplier part", "supplier bill"),
        "hr_payroll": ("pay plan", "emergency contact", "bank file", "employee card",
                       "staff badge", "pay month", "pay slip"),
    }
    lowered = text.lower()
    for module, expressions in phrases.items():
        scores[module] += 2 * sum(phrase in lowered for phrase in expressions)
    if hint in scores:
        scores[hint] += 0.25
    winner = max(scores, key=scores.get)
    return winner if scores[winner] >= 1 else "other"


@dataclass
class Source:
    id: str
    source_type: str
    module: str
    symptom: str
    context: str
    answer: str
    steps: list[str]
    codes: list[str]
    technical: bool = False
    manual: bool = False
    needs_context: bool = False


def build_sources(tickets_path):
    tickets = json.loads(Path(tickets_path).read_text(encoding="utf-8-sig"))
    sources = []
    for ticket in tickets:
        answer = ticket["solution"]
        context = ticket["root_cause"]
        symptom = ticket_text(ticket)
        # Historic portal labels can be incorrect, so include the resolved cause.
        module = classify_module(symptom + " " + context, ticket.get("module"))
        technical = ticket["resolved_by_role"] == "developer" or "assigned developer only" in answer.lower()
        manual = bool(re.search(
            r"\b(?:project team|account manager|outside ERP support|client['’]s IT team)\b",
            answer, re.I))
        sources.append(Source(
            ticket["ticket_id"], "ticket", module, symptom, context, answer,
            ticket["resolution_steps"], ticket.get("error_codes", []) + ticket.get("config_keys", []),
            technical, manual, answer.lower().startswith("after asking"),
        ))
    for file in sorted((ROOT / "data/modules").glob("*.txt")):
        module = file.stem
        source_id = "MOD-" + module.upper()
        for paragraph in file.read_text(encoding="utf-8").splitlines():
            # The common-call bullets pair a symptom and a support action.
            if paragraph.startswith("- ") and ":" in paragraph:
                symptom, answer = paragraph[2:].split(":", 1)
                sources.append(Source(source_id, "module_note", module, symptom,
                                      "", answer.strip(), [], []))
            elif len(tokens(paragraph)) >= 5 and not paragraph.endswith(":"):
                # General flows can provide context for support investigations.
                sources.append(Source(source_id, "module_note", module, paragraph,
                                      "", paragraph, [], [], needs_context=True))
    return sources


def write_index(tickets_path):
    sources = build_sources(tickets_path)
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps([asdict(source) for source in sources],
                                     ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(sources)


def load_sources():
    if INDEX_FILE.exists():
        return [Source(**item) for item in json.loads(INDEX_FILE.read_text(encoding="utf-8"))]
    return build_sources(DEFAULT_TICKETS)


class WeightedIndex:
    """Sparse, L2-normalized TF-IDF vectors with inverted postings."""

    def __init__(self, documents, feature_function):
        self.feature_function = feature_function
        counts = [feature_function(document) for document in documents]
        frequencies = Counter(term for counter in counts for term in counter)
        self.idf = {term: math.log((1 + len(counts)) / (1 + df)) + 1
                    for term, df in frequencies.items()}
        self.postings = defaultdict(list)
        for index, counter in enumerate(counts):
            for term, weight in self.vector(counter).items():
                self.postings[term].append((index, weight))

    def vector(self, counter):
        weights = {term: (1 + math.log(count)) * self.idf[term]
                   for term, count in counter.items() if term in self.idf}
        norm = math.sqrt(sum(weight ** 2 for weight in weights.values()))
        return {term: weight / norm for term, weight in weights.items()} if norm else {}

    def search(self, text):
        scores = defaultdict(float)
        for term, weight in self.vector(self.feature_function(text)).items():
            for index, document_weight in self.postings[term]:
                scores[index] += weight * document_weight
        return scores


@dataclass
class Match:
    source: Source
    score: float
    shared_terms: int
    exact_code: bool


class KnowledgeBase:
    def __init__(self, sources):
        self.sources = sources
        symptoms = [source.symptom for source in sources]
        self.words = WeightedIndex(symptoms, features)
        self.characters = WeightedIndex(symptoms, char_features)
        contexts = [source.symptom + " " + (source.answer if source.source_type == "module_note"
                                             else source.context) for source in sources]
        self.context = WeightedIndex(contexts, features)
        self.causes = WeightedIndex([source.context for source in sources], features)
        self.term_sets = [set(tokens(context)) for context in contexts]
        self.code_index = defaultdict(set)
        for index, source in enumerate(sources):
            for code in source.codes:
                self.code_index[code.upper()].add(index)

    def search(self, text, module, limit=12):
        word_scores = self.words.search(text)
        char_scores = self.characters.search(text)
        context_scores = self.context.search(text)
        cause_scores = self.causes.search(text)
        query_terms = set(tokens(text))
        code_matches = set()
        for code in extract_codes(text):
            code_matches.update(self.code_index.get(code, ()))
        candidates = set(word_scores) | set(char_scores) | set(context_scores) | set(cause_scores) | code_matches
        matches = []
        intent = acceptance_intent(text)
        for index in candidates:
            source = self.sources[index]
            word = word_scores.get(index, 0)
            char = char_scores.get(index, 0)
            context = context_scores.get(index, 0)
            cause = cause_scores.get(index, 0)
            shared = len(query_terms & self.term_sets[index])
            score = 0.52 * word + 0.23 * char + 0.25 * context
            if source.needs_context and source.source_type == "ticket" and shared >= 3:
                # A clarified historical case may have a sparse original
                # description but a well-described diagnosis.
                score = max(score, 0.4 * word + 0.15 * char + 0.45 * cause)
            if shared < 2:
                score *= 0.65
            if module != "other" and source.module == module:
                score += 0.07
            exact = index in code_matches
            if exact:
                score = 0.48 + 0.52 * min(score, 1)
            source_intent = acceptance_intent(source.symptom + " " + source.context
                                              + " " + source.answer)
            if intent and source_intent and intent != source_intent:
                continue
            matches.append(Match(source, min(score, 1), shared, exact))
        return sorted(matches, key=lambda match: (-match.score, match.source.id,
                                                  match.source.symptom))[:limit]
