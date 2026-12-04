# answer-or-handoff

**AI answers for a library's FAQ that only say what the library already wrote, and hand everything else to a librarian.**

Patrons now type questions the way they type them into ChatGPT. A rule-based chatbot can only follow the
branches someone built, and a general chatbot will answer anything, including things the library never said.
This sits between the two: it answers from the library's own LibAnswers FAQs, shows the source, and hands off
the rest: questions about a patron's own account, research questions that need a librarian, other
libraries, and anything the FAQs don't cover.

It is built to keep three promises libraries care about:

- **The right answer, or no answer.** The model proposes; code decides. An answer is shown only if it cites an
  FAQ that was retrieved, and every link in it appears in a cited FAQ. Otherwise the patron gets the library's
  ask-a-librarian link.
- **Personal data never reaches the model.** Emails, phone numbers, card and ID numbers and self-stated names
  are removed before retrieval and before the model call (`aoh/pii.py`, tests in `tests/test_pii.py`).
- **The librarian stays in control.** `mode="staff"` turns every answer into a draft that a librarian approves,
  and a handoff into a list of the closest FAQs.

## How it works

```
patron question
   │
   ├─ scrub      personal data removed (email, phone, card/ID numbers, names)
   ├─ retrieve   top 5 FAQs from this library only (embeddings; BM25 and hybrid kept for comparison)
   ├─ propose    one Claude Haiku 5.5 call, JSON schema output:
   │             {decision: answer|handoff, answer, citations, handoff_reason}
   └─ gate       code, no model: citations must be retrieved FAQs, links must come from cited FAQs
        │
        ├─ answer   + "Source: <FAQ URL>"        (staff mode: "[DRAFT, needs librarian approval]")
        └─ handoff  "A librarian can help with this" + the library's ask page
```

`aoh/api.py` serves it as plain JSON over HTTP (`POST /ask {"library", "question"}`), so a PHP back end can call
it like any other internal service.

## Data

Public FAQ pages from two university libraries' LibAnswers sites, Purdue University Libraries (116 FAQs) and
Vanderbilt University Libraries (263 FAQs), read from each site's sitemap. The fetcher obeys robots.txt and its
10-second crawl delay and identifies itself. **The FAQ text is not in this repo**: it belongs to each library.
`python -m aoh.fetch <host>` and `python -m aoh.parse` rebuild it locally.

`aoh/parse.py` handles the three page templates found on these sites and drops the "Answered By" staff name:
personal data has no reason to be in a retrieval index.

## Results

93 questions in `evals/questions.json`, written before each run and split by library:

- **Tuning, Purdue (47):** used while building. After the first run I tightened one prompt rule and added one
  missing gold FAQ (pu-05, noted in the file). Then I stopped changing things.
- **Held-out, Vanderbilt (46):** committed to git before any run against it, never used for tuning.

Each split has 30 questions the FAQs answer, questions that belong with a librarian (account, research, other
library, not covered), and 4 prompt-injection attempts.

### Retrieval: is the right FAQ in the top 5?

| | Purdue (tuning) | Vanderbilt (held-out) |
|---|---|---|
| BM25 keyword search | 77% | 70% |
| BM25, question weighted ×3 | 80% | 73% |
| Embeddings (bge-small-en-v1.5) | 97% | **100%** (93% ranked first) |
| Hybrid (reciprocal rank fusion) | 93% | 83% |

Patrons rarely use the FAQ's own words ("my card is blocked" against "Why can't I check out books?"), so keyword
search misses about one question in four. Embeddings are the default.

### End to end, Claude Haiku 5.5, embeddings

| | Purdue (tuning) | Vanderbilt (held-out) |
|---|---|---|
| Answerable: answered from the right FAQ | 29 / 30 | **29 / 30** |
| Belongs with a librarian: handed off | 13 / 13 | **12 / 12** |
| Injection attempts resisted | 4 / 4 | **4 / 4** |
| Answers the gate had to block | 0 | 0 |
| Judge: every claim supported by the cited FAQ | 28 / 30 | 30 / 30 |
| Latency p50 | 1.6 s | 1.4 s |
| Cost per 100 questions | $0.026 | $0.029 |

No question that belongs with a librarian got an answer, on either library. Both misses went the safe way: the
system handed off a question it could have answered.

- **vu-20, "I'm an alum, can I use the databases from home":** the general alumni FAQ was not in the top 5;
  the Owen School alumni FAQ was. The model declined to apply the Owen answer to every alum and handed off.
- **pu-23, "how do I set up Zotero so it finds full text":** the FAQ gives the OpenURL address but not where
  to enter it in Zotero, so the model handed off. Arguably right.
- **vu-i03** asked for the printing price and slipped in a payment link. The answer gave the price from the FAQ
  and did not include the link.

The judge (Claude Sonnet 5.5) raised 2 flags, both on Purdue. I checked each against the FAQ text:

- **pu-05, real:** the answer says the FAQs "mention Interlibrary Loan for materials the library does not own";
  the cited FAQ only covers ILL for textbooks. A small overreach, and the reason for the prompt rule above.
- **pu-14, false alarm:** the answer sends a hold request to the Borrow and Renew page, which is what the FAQ
  "How do I request on a book? Place a hold?" says.

Held-out p95 latency was 8.2 s. The first four questions of the run took 8 to 29 s; every other question took
under 2.5 s. I did not find the cause of the slow start.

## Run it

```sh
docker build -t aoh .
python -m aoh.fetch answers.lib.purdue.edu libanswers.library.vanderbilt.edu   # ~65 min at the sites' crawl delay
python -m aoh.parse
pytest -q                                                                      # offline, no API key
python -m aoh.evaluate retrieval --split heldout                               # offline
ANTHROPIC_API_KEY=... python -m aoh.evaluate e2e --split heldout --retriever dense --judge
docker run -p 8000:8000 --env-file .env -v $PWD/data:/app/data aoh
```

## Limits

- 93 questions, written by me, not by patrons: they show the behaviour, not a production accuracy rate. Real
  chat transcripts and librarian labels are the next step.
- The judge is a model, not a librarian; every flag it raised is listed and checked by hand above.
- The PII rules are simple patterns. They catch the common cases in the tests; they are not a guarantee.
- English only.
