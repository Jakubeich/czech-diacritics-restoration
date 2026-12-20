/** Typy a volání FastAPI backendu (app/server.py). */

export type ModelId = "bilstm" | "transformer" | "dictionary";

export interface ModelInfo {
  id: ModelId;
  label: string;
  /** Přesnost na slova na testovací sadě (0–1), pokud je známá. */
  word_acc: number | null;
}

export interface ModelsResponse {
  default: ModelId;
  models: ModelInfo[];
}

export interface RestoreResponse {
  text: string;
  model: ModelId;
  ms: number;
  /** Pozice znaků, kterým model doplnil diakritiku. */
  changed: number[];
}

async function asJson<T>(r: Response): Promise<T> {
  if (!r.ok) {
    try {
      const body = await r.json();
      throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail));
    } catch (e) {
      if (e instanceof Error && !(e instanceof SyntaxError)) throw e;
      // Odpověď není JSON z FastAPI: Next.js se nedovolal na backend.
      throw new Error(
        r.status >= 500
          ? "Backend neodpovídá. Běží uvicorn app.server:app --port 8000?"
          : `HTTP ${r.status} ${r.statusText}`,
      );
    }
  }
  return r.json() as Promise<T>;
}

export async function fetchModels(): Promise<ModelsResponse> {
  return asJson(await fetch("/api/models"));
}

export async function restore(text: string, model: ModelId): Promise<RestoreResponse> {
  return asJson(
    await fetch("/restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model }),
    }),
  );
}
