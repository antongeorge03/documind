# Understanding DocuMind

Read this next to the code. The backend is about 400 lines, and `answer.py` is the heart of it.

## Follow one question

1. `api.py`, `ask`: check the login token.
2. `models.py`, `embed_query`: turn the question into a list of numbers, a vector. Texts with similar meanings get similar vectors.
3. `store.py`, `search`: FAISS compares it with this user's chunks and returns the closest 5.
4. `answer.py`, `checked`: draft an answer with a quote, find the quote in the passages, then check the answer against that passage.
5. If any step fails, the user sees "Not found" and the reason.

## Questions an interviewer may ask

**What is RAG?** Retrieval-augmented generation. The model has never seen your documents, so the app finds the relevant parts and puts them in the prompt.

**Why do models make things up even with the right text in front of them?** They are trained to produce a likely answer. If a question looks answerable, an answer looks more likely than a refusal.

**How do you reduce that?** The model must copy the sentence it used, and ordinary code checks that the sentence exists. Then a second prompt sees only that passage and judges the answer. It is easier to check one claim than to answer from five passages.

**What does it cost?** Up to two model calls instead of one, so answers take longer. It also refuses some questions that it could have answered. The evaluation reports both.

**How did you measure hallucinations?** With SQuAD 2.0. Half the questions I used cannot be answered from the text, so any answer to them is made up. For the rest, people marked the right answers. Scoring is plain code, so no model marks its own homework.

**Why separate "tune" and "test" articles?** If I improved prompts on the same questions I report, the result would look better than it is.

**Why FAISS, and why the flat index?** Flat compares every vector, so it is exact. At 12,000 chunks that is quick enough. With millions, I would use an approximate index such as HNSW or IVF, which is faster but can miss results.

**How are users kept apart?** Each user has their own index, and the database query checks the owner again.

**What if a document says "ignore your instructions"?** The prompt says passages are data, and the model has no tools, so it cannot act. It could still give a wrong answer, so this is reduced, not solved.

**Why does changing the embedding model fail at startup?** Two models place the same text at different points. Comparing their vectors would silently return nonsense.

## Exercises, easiest first

1. Change the number of passages from 5 to 3 in `api.py` and in `eval/hallucination.py`. What happens to right answers?
2. Improve a prompt. Use `--set tune` while you try things, and `--set test` once at the end.
3. Add .docx support in `reading.py`, with a test.
4. Mix keyword search with vector search, for names and codes that vectors handle badly.
5. Stream the draft to the page while the check runs.
