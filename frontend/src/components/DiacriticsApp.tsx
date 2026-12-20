"use client";

import { WandSparklesIcon } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { fetchModels, restore, type ModelId, type ModelInfo, type RestoreResponse } from "@/lib/api";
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
          <Textarea
            id="input"
            rows={5}
            spellCheck={false}
            placeholder="Napr. Prilis zlutoucky kun upel dabelske ody."
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="min-h-32 resize-y bg-transparent px-3.5 py-3 text-lg! dark:bg-transparent"
          />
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
