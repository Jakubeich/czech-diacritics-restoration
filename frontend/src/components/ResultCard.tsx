"use client";

import { CopyIcon, OctagonAlertIcon } from "lucide-react";
import { toast } from "sonner";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import type { ModelInfo, RestoreResponse } from "@/lib/api";
import { percent } from "@/lib/format";
import { Highlighted } from "./Highlighted";

interface Props {
  result: RestoreResponse | null;
  comparison: RestoreResponse[] | null;
  models: ModelInfo[];
  error: string | null;
  loading: boolean;
}

export function ResultCard({ result, comparison, models, error, loading }: Props) {
  const info = result && models.find((m) => m.id === result.model);
  const label = (id: string) => models.find((m) => m.id === id)?.label ?? id;

  async function copy() {
    if (!result) return;
    await navigator.clipboard.writeText(result.text);
    toast.success("Text zkopírován do schránky");
  }

  return (
    <Card aria-busy={loading} className="[--card-spacing:--spacing(5)]">
      <CardHeader className="flex flex-wrap items-center gap-3">
        <CardTitle className="mr-auto text-[0.9rem] font-semibold">Výsledek</CardTitle>
        {result && !error && (
          <div className="flex items-center gap-2 text-[0.85rem] text-muted-foreground tabular-nums">
            <span>
              {info?.label ?? result.model} · {result.ms} ms
            </span>
            {info?.word_acc != null && <Badge variant="secondary">{percent(info.word_acc)} % slov</Badge>}
          </div>
        )}
        <CardAction>
          <Button variant="outline" size="sm" onClick={copy} disabled={!result || !!error}>
            <CopyIcon /> Kopírovat
          </Button>
        </CardAction>
      </CardHeader>

      <CardContent>
        {error ? (
          <Alert variant="destructive">
            <OctagonAlertIcon />
            <AlertTitle>Chyba</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        ) : (
          <div
            className={`min-h-[3.2em] text-xl break-words whitespace-pre-wrap transition-opacity ${loading ? "opacity-60" : ""}`}
            aria-live="polite"
          >
            {result && <Highlighted text={result.text} changed={result.changed} />}
          </div>
        )}

        {!error &&
          comparison?.map((r) => (
            <div key={r.model}>
              <Separator className="my-3" />
              <h3 className="mb-0.5 text-[0.8rem] font-semibold tracking-[0.06em] text-muted-foreground uppercase">
                {label(r.model)} · {r.ms} ms
              </h3>
              <div className="text-base whitespace-pre-wrap">
                <Highlighted text={r.text} changed={r.changed} />
              </div>
            </div>
          ))}
      </CardContent>

      <CardFooter className="border-0 bg-transparent pt-0 text-[0.8rem] text-muted-foreground">
        Zvýrazněná písmena model změnil.
      </CardFooter>
    </Card>
  );
}
