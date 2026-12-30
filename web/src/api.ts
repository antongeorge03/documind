export interface Doc { id: number; name: string; chunks: number }
export interface Source { document: string; page: number; text: string }
export interface Answer { found: boolean; answer: string | null; quote: string | null; source: Source | null; why: string | null }

// Kept in memory only: a script injected into the page could read localStorage later.
let token = "";
let onLogout = () => {};
export const setOnLogout = (f: () => void) => { onLogout = f; };
export const logout = () => { token = ""; onLogout(); };

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (typeof init.body === "string") headers.set("Content-Type", "application/json");
  let r: Response;
  try {
    r = await fetch(`/api${path}`, { ...init, headers });
  } catch {
    throw new Error("Cannot reach DocuMind. Is it running?");
  }
  if (r.status === 401 && token) logout();
  if (r.status === 204) return undefined as T;
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = body.detail; // a sentence from us, or a list of field errors from FastAPI
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((e) => `${e.loc.at(-1)}: ${e.msg}`).join("; ") : "Something went wrong");
  }
  return body;
}

export async function enter(how: "login" | "signup", name: string, password: string) {
  token = (await call<{ token: string }>(`/${how}`, { method: "POST", body: JSON.stringify({ name, password }) })).token;
}
export const listDocs = () => call<Doc[]>("/documents");
export const removeDoc = (id: number) => call<void>(`/documents/${id}`, { method: "DELETE" });
export const ask = (question: string) => call<Answer>("/ask", { method: "POST", body: JSON.stringify({ question }) });
export function upload(file: File) {
  const body = new FormData();
  body.append("file", file);
  return call<Doc>("/documents", { method: "POST", body });
}
