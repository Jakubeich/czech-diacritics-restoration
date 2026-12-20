import { Fragment } from "react";

/** Vypíše text a zvýrazní znaky, kterým model doplnil diakritiku. */
export function Highlighted({ text, changed }: { text: string; changed: number[] }) {
  const set = new Set(changed);
  // Sousední změněné znaky spojíme do jednoho <mark>, ať DOM nemá prvek na každé písmeno.
  const parts: { s: string; mark: boolean }[] = [];
  for (let i = 0; i < text.length; i++) {
    const mark = set.has(i);
    const last = parts[parts.length - 1];
    if (last && last.mark === mark) last.s += text[i];
    else parts.push({ s: text[i], mark });
  }
  return (
    <>
      {parts.map((p, i) =>
        p.mark ? (
          <mark key={i} className="rounded-[3px] bg-highlight px-px font-semibold text-highlight-foreground">
            {p.s}
          </mark>
        ) : (
          <Fragment key={i}>{p.s}</Fragment>
        ),
      )}
    </>
  );
}
