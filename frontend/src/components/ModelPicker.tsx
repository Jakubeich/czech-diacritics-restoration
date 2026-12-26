import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { ModelId, ModelInfo } from "@/lib/api";
import { percent } from "@/lib/format";

interface Props {
  models: ModelInfo[];
  value: ModelId | null;
  onChange: (id: ModelId) => void;
}

/** Přepínač modelu (shadcn ToggleGroup); tooltip ukazuje přesnost modelu na testovací sadě. */
export function ModelPicker({ models, value, onChange }: Props) {
  return (
    <ToggleGroup
      type="single"
      spacing={0}
      value={value ?? ""}
      // Kliknutí na už vybraný model by výběr zrušilo; to nechceme.
      // Zvýraznění je přes aria-checked: data-state na tlačítku přepisuje Tooltip.
      onValueChange={(v) => v && onChange(v as ModelId)}
      aria-label="Model"
      className="max-w-full flex-wrap rounded-[1.2rem] border p-[3px]"
    >
      {models.map((m) => (
        <Tooltip key={m.id}>
          <TooltipTrigger asChild>
            <ToggleGroupItem
              value={m.id}
              size="sm"
              className="rounded-full! px-3 text-[0.85rem] font-normal text-muted-foreground aria-checked:bg-foreground aria-checked:text-background hover:aria-checked:bg-foreground hover:aria-checked:text-background"
            >
              {m.label.replace(" (baseline)", "")}
            </ToggleGroupItem>
          </TooltipTrigger>
          {m.word_acc != null && (
            <TooltipContent>Přesnost na slova (test): {percent(m.word_acc)} %</TooltipContent>
          )}
        </Tooltip>
      ))}
    </ToggleGroup>
  );
}
