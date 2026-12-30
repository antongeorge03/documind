import { type ChangeEvent, type FormEvent, useEffect, useState } from "react";

import { type Answer, type Doc, ask, enter, listDocs, logout, removeDoc, setOnLogout, upload } from "./api";

const message = (e: unknown) => (e as Error).message;

function Login({ onDone }: { onDone: () => void }) {
  const [how, setHow] = useState<"login" | "signup">("login");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    setBusy(true);
    setError("");
    try {
      await enter(how, String(f.get("name")), String(f.get("password")));
      onDone();
    } catch (err) {
      setError(message(err));
      setBusy(false);
    }
  }

  return (
    <form className="card login" onSubmit={submit}>
      <h1>DocuMind</h1>
      <p>Ask questions about your documents. Every answer shows the sentence it came from.</p>
      <label>Name<input name="name" autoComplete="username" minLength={3} required /></label>
      <label>Password (10 characters or more)
        <input name="password" type="password" minLength={10} required
          autoComplete={how === "login" ? "current-password" : "new-password"} />
      </label>
      <button disabled={busy}>{how === "login" ? "Log in" : "Create account"}</button>
      <button type="button" className="link" onClick={() => { setHow(how === "login" ? "signup" : "login"); setError(""); }}>
        {how === "login" ? "New here? Create an account" : "I already have an account"}
      </button>
      <p role="alert" className="error">{error}</p>
    </form>
  );
}

function Documents() {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const load = () => listDocs().then(setDocs, (e) => setStatus(message(e)));
  useEffect(() => { load(); }, []);

  async function add(e: ChangeEvent<HTMLInputElement>) {
    const input = e.currentTarget;
    const files = [...(input.files ?? [])];
    const problems: string[] = [];
    setBusy(true);
    for (const f of files) {
      setStatus(`Reading ${f.name}…`);
      try { await upload(f); } catch (err) { problems.push(`${f.name}: ${message(err)}`); }
    }
    input.value = ""; // so the same file can be chosen again
    setBusy(false);
    setStatus(problems.join(" "));
    load();
  }

  async function remove(d: Doc) {
    if (!confirm(`Delete ${d.name}?`)) return;
    try { await removeDoc(d.id); setStatus(""); } catch (e) { setStatus(message(e)); }
    load();
  }

  return (
    <section className="card">
      <h2>Documents</h2>
      <label className="file">Add PDF, .txt or .md files
        <input type="file" multiple accept=".pdf,.txt,.md" onChange={add} disabled={busy} />
      </label>
      <p role="status" className="muted">{status}</p>
      {docs.length === 0 ? <p className="muted">No documents yet.</p> : (
        <ul className="docs">
          {docs.map((d) => (
            <li key={d.id}>
              <span>{d.name} <small className="muted">{d.chunks} {d.chunks === 1 ? "part" : "parts"}</small></span>
              <button className="link" onClick={() => remove(d)} aria-label={`Delete ${d.name}`}>Delete</button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

type Entry = { id: number; question: string; answer?: Answer; error?: string };

function Ask() {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [question, setQuestion] = useState("");
  const busy = entries.some((e) => !e.answer && !e.error);

  async function submit(e: FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q || busy) return;
    const id = Date.now();
    setEntries((all) => [{ id, question: q }, ...all]);
    setQuestion("");
    const got = await ask(q).then((answer) => ({ answer }), (err) => ({ error: message(err) }));
    setEntries((all) => all.map((x) => (x.id === id ? { ...x, ...got } : x)));
  }

  return (
    <section className="card">
      <h2>Ask</h2>
      <form onSubmit={submit} className="ask">
        <input aria-label="Your question" value={question} maxLength={1000} onChange={(e) => setQuestion(e.target.value)}
          placeholder="How many vacation days do I get?" />
        <button disabled={busy || !question.trim()}>Ask</button>
      </form>
      <div aria-live="polite">
        {entries.map(({ id, question: q, answer: a, error }) => (
          <article key={id}>
            <h3>{q}</h3>
            {error ? <p className="error">{error}</p> : !a ? <p className="muted">Reading and checking…</p> : a.found && a.source ? (
              <>
                <p className="answer">{a.answer}</p>
                <blockquote>{a.quote}</blockquote>
                <p className="muted">{a.source.document}, page {a.source.page}</p>
              </>
            ) : <p><strong>Not found.</strong> <span className="muted">Reason: {a.why}.</span></p>}
          </article>
        ))}
      </div>
    </section>
  );
}

export default function App() {
  const [inside, setInside] = useState(false);
  useEffect(() => setOnLogout(() => setInside(false)), []);
  if (!inside) return <main><Login onDone={() => setInside(true)} /></main>;
  return (
    <main>
      <header><h1>DocuMind</h1><button className="link" onClick={logout}>Log out</button></header>
      <Ask />
      <Documents />
    </main>
  );
}
