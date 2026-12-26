"use client";

import { WandSparklesIcon } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { fetchModels, fetchSuggestion, restore, type ModelId, type ModelInfo, type RestoreResponse } from "@/lib/api";
import { DEFAULT_TEXT } from "@/lib/examples";
import { Examples } from "./Examples";
import { ModelPicker } from "./ModelPicker";
import { ResultCard } from "./ResultCard";

const DEBOUNCE_MS = 250;

export function DiacriticsApp() {
  const [text, setText] = useState(DEFAULT_TEXT);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [model, setModel] = useState<ModelId | null>(null);
  const [live, setLive] = useState(true);
  const [compare, setCompare] = useState(false);

  // Věta nabízená v prázdném poli; vloží se klávesou Tab.
  const [suggestion, setSuggestion] = useState<string | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const offered = text === "" && suggestion !== null;

  const [result, setResult] = useState<RestoreResponse | null>(null);
  const [comparison, setComparison] = useState<RestoreResponse[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  // Čítač požadavků: zobrazí se jen odpověď na poslední dotaz, starší se zahodí.
  const seq = useRef(0);

  useEffect(() => {
    fetchModels()
      .then((r) => {
        setModels(r.models);
        setModel(r.default);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  const run = useCallback(
    async (input: string) => {
      if (!model) return;
      const my = ++seq.current;
      if (!input.trim()) {
        setResult(null);
        setComparison(null);
        setError(null);
        return;
      }
      setLoading(true);
      try {
        const [main, all] = await Promise.all([
          restore(input, model),
          compare ? Promise.all(models.map((m) => restore(input, m.id))) : Promise.resolve(null),
        ]);
        if (my !== seq.current) return;
        setResult(main);
        setComparison(all);
        setError(null);
      } catch (e) {
        if (my === seq.current) setError((e as Error).message);
      } finally {
        if (my === seq.current) setLoading(false);
      }
    },
    [model, models, compare],
  );

  // Při změně modelu nebo přepínače porovnání přepočítat hned.
  useEffect(() => {
    run(text);
  }, [run]);

  // Při psaní přepočítat s malým zpožděním.
  useEffect(() => {
    if (!live) return;
    const t = setTimeout(() => run(text), DEBOUNCE_MS);
    return () => clearTimeout(t);
  }, [text, live]);

  // Návrh je jen doplněk: když se nenačte, zůstane obyčejný placeholder.
  const nextSuggestion = useCallback(() => {
    fetchSuggestion().then(setSuggestion, () => setSuggestion(null));
  }, []);

  useEffect(nextSuggestion, [nextSuggestion]);

  function acceptSuggestion() {
    if (!suggestion) return;
    pickExample(suggestion);
    input.current?.focus();
    nextSuggestion();
  }

  // Tab vkládá jen do prázdného pole; jinak (a se Shiftem) dál přechází na další prvek stránky.
  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key !== "Tab" || e.shiftKey || e.ctrlKey || e.altKey || e.metaKey || !offered) return;
    e.preventDefault();
    acceptSuggestion();
  }

  function pickExample(ex: string) {
    setText(ex);
    run(ex);
  }

  return (
    <div className="flex flex-col gap-[18px]">
      <Card className="[--card-spacing:--spacing(5)]">
        <CardHeader className="flex flex-wrap items-center gap-3">
          <Label htmlFor="input" className="mr-auto text-[0.9rem] font-semibold">
            Text bez diakritiky
          </Label>
          <ModelPicker models={models} value={model} onChange={setModel} />
        </CardHeader>
        <CardContent className="flex flex-col gap-3.5">
          <div className="relative">
            <Textarea
              id="input"
              ref={input}
              rows={5}
              spellCheck={false}
              placeholder={suggestion ?? "Napr. Prilis zlutoucky kun upel dabelske ody."}
              aria-describedby={offered ? "suggestion-hint" : undefined}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={onKeyDown}
              className="min-h-32 resize-y bg-transparent px-3.5 pt-3 pb-10 text-lg! dark:bg-transparent"
            />
            {offered && (
              <button
                type="button"
                id="suggestion-hint"
                onClick={acceptSuggestion}
                className="absolute bottom-2.5 left-3.5 flex cursor-pointer items-center gap-1.5 text-[0.8rem] text-muted-foreground hover:text-foreground"
              >
                <kbd className="rounded border bg-muted px-1.5 py-0.5 font-sans text-[0.75rem]">Tab</kbd>
                vložit navrženou větu
              </button>
            )}
          </div>
          <Examples onPick={pickExample} />
          <div className="flex flex-wrap items-center gap-5">
            <Button size="lg" className="px-4.5 font-semibold" onClick={() => run(text)}>
              <WandSparklesIcon /> Doplnit diakritiku
            </Button>
            <div className="flex items-center gap-2">
              <Switch id="live" checked={live} onCheckedChange={setLive} />
              <Label htmlFor="live" className="font-normal text-muted-foreground">
                doplňovat při psaní
              </Label>
            </div>
            <div className="flex items-center gap-2">
              <Switch id="compare" checked={compare} onCheckedChange={setCompare} />
              <Label htmlFor="compare" className="font-normal text-muted-foreground">
                porovnat všechny modely
              </Label>
            </div>
          </div>
        </CardContent>
      </Card>

      <ResultCard result={result} comparison={comparison} models={models} error={error} loading={loading} />
    </div>
  );
}
