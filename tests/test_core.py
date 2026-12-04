"""Offline tests: parser, gate, retrieval scoping, and the ask() flow with a fake model."""
from datetime import date

from aoh.answer import ask, gate
from aoh.parse import parse_page
from aoh.retrieve import indexes
from aoh.stats import analyse

PAGE = """<html><head><link rel="canonical" href="https://ask.example.edu/faq/101"></head><body>
<div class="s-la-box"><div class="s-la-box-title"><h2>How do I renew a book?</h2></div>
<div class="s-la-faq-answer"><div class="s-la-faq-answer-body">
<p>Sign in to <a href="https://catalog.example.edu/account">My Account</a> and choose Renew.</p>
<ul><li>Recalled items cannot be renewed.</li></ul></div>
<div class="s-la-faq-topics"><span class="label label-topic"><a>Borrowing</a></span></div>
<div class="s-la-faq-meta"><li class="s-la-faq-updated"><span class="s-la-faq-meta-value">Mar 3, 2024</span></li>
<li class="s-la-faq-owner"><span class="s-la-faq-meta-value">Jane Librarian</span></li></div>
</div></div></div></body></html>"""


def faq(i, q, a, lib="ask.example.edu"):
    return {"id": f"{lib}:{i}", "library": lib, "faq_id": str(i), "url": f"https://{lib}/faq/{i}",
            "question": q, "answer": a, "topics": [], "updated": "2025-01-01"}


CORPUS = [
    faq(1, "How do I renew a book?", "Sign in to My Account <https://catalog.example.edu/account> and choose Renew."),
    faq(2, "Where can I print?", "Printers are on floor 2 of the main library."),
    faq(3, "What are the library hours?", "Hours are posted at <https://example.edu/hours>."),
    faq(9, "How do I renew a book?", "Use the other catalog.", lib="other.example.org"),
]


def test_parse_page_extracts_fields_and_drops_staff_name():
    rec = parse_page(PAGE, "ask.example.edu", "101")
    assert rec["question"] == "How do I renew a book?"
    assert "<https://catalog.example.edu/account>" in rec["answer"]
    assert "- Recalled items" in rec["answer"]
    assert rec["topics"] == ["Borrowing"]
    assert rec["updated"] == "2024-03-03"
    assert "Jane" not in str(rec)


def test_gate_accepts_cited_answer_with_source_link():
    prop = {"decision": "answer", "answer": "Renew at https://catalog.example.edu/account.", "citations": ["ask.example.edu:1"]}
    assert gate(prop, CORPUS[:3]) == ("answer", "")


def test_gate_rejects_uncited_answer():
    assert gate({"decision": "answer", "answer": "x", "citations": []}, CORPUS[:3])[1] == "uncited"


def test_gate_rejects_citation_outside_retrieved_set():
    prop = {"decision": "answer", "answer": "x", "citations": ["other.example.org:9"]}
    assert gate(prop, CORPUS[:3])[0] == "handoff"


def test_gate_rejects_invented_link():
    prop = {"decision": "answer", "answer": "See https://example.edu/renew-now", "citations": ["ask.example.edu:1"]}
    decision, why = gate(prop, CORPUS[:3])
    assert decision == "handoff" and "link not in a cited FAQ" in why


def test_gate_rejects_link_from_uncited_faq():
    # the hours link exists in FAQ 3, but the answer cites only FAQ 1
    prop = {"decision": "answer", "answer": "Hours: https://example.edu/hours", "citations": ["ask.example.edu:1"]}
    assert gate(prop, CORPUS[:3])[0] == "handoff"


def test_retrieval_is_scoped_to_one_library():
    idx = indexes(CORPUS)
    hits = [d for d, _ in idx["ask.example.edu"].bm25_q("renew a book", 5)]
    assert hits[0] == "ask.example.edu:1"
    assert all(h.startswith("ask.example.edu:") for h in hits)


def test_ask_turns_model_handoff_into_librarian_link():
    idx = indexes(CORPUS)["ask.example.edu"]
    fake = lambda q, lib, faqs: ({"decision": "handoff", "answer": "", "citations": [], "handoff_reason": "account"}, 10, 5, 0.1)
    r = ask("Is my book overdue?", "ask.example.edu", idx, "bm25_q", proposer=fake)
    assert r.decision == "handoff" and "https://ask.example.edu/" in r.answer and r.reason == "account"


def test_ask_appends_source_urls():
    idx = indexes(CORPUS)["ask.example.edu"]
    fake = lambda q, lib, faqs: ({"decision": "answer", "answer": "Sign in to My Account and choose Renew.",
                                  "citations": ["ask.example.edu:1"], "handoff_reason": ""}, 10, 5, 0.1)
    r = ask("renew a book", "ask.example.edu", idx, "bm25_q", proposer=fake)
    assert r.decision == "answer" and "Source: https://ask.example.edu/faq/1" in r.answer


def test_analyse_counts_near_duplicates_and_stale():
    corpus = CORPUS[:3] + [faq(4, "How can I renew a book?", "Same as above.")]
    corpus[1]["updated"] = "2020-01-01"
    res = analyse(corpus, today=date(2026, 12, 4))["ask.example.edu"]
    assert res["faqs"] == 4
    assert res["near_duplicate_question_pairs"] == 1
    assert res["updated_over_2y_ago"] == 1


def test_model_never_sees_personal_data():
    idx = indexes(CORPUS)["ask.example.edu"]
    seen = []
    def fake(q, lib, faqs):
        seen.append(q)
        return {"decision": "handoff", "answer": "", "citations": [], "handoff_reason": "account"}, 1, 1, 0.0
    r = ask("My name is Ana Ruiz, card 21234005678910, can I renew a book? ana@x.edu", "ask.example.edu", idx,
            "bm25_q", proposer=fake)
    assert "Ana" not in seen[0] and "21234005678910" not in seen[0] and "ana@x.edu" not in seen[0]
    assert "Ana" not in r.question and r.pii["email"] == 1


def test_staff_mode_marks_draft_and_lists_closest_faqs_on_handoff():
    idx = indexes(CORPUS)["ask.example.edu"]
    ok = lambda q, lib, faqs: ({"decision": "answer", "answer": "Sign in to My Account and choose Renew.",
                                "citations": ["ask.example.edu:1"], "handoff_reason": ""}, 1, 1, 0.0)
    no = lambda q, lib, faqs: ({"decision": "handoff", "answer": "", "citations": [], "handoff_reason": "not covered"}, 1, 1, 0.0)
    assert ask("renew a book", "ask.example.edu", idx, "bm25_q", proposer=ok, mode="staff").answer.startswith("[DRAFT")
    r = ask("renew a book", "ask.example.edu", idx, "bm25_q", proposer=no, mode="staff")
    assert r.answer.startswith("No draft: not covered") and "https://ask.example.edu/faq/1" in r.answer
