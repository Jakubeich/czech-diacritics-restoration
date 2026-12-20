import { Button } from "@/components/ui/button";
import { EXAMPLES } from "@/lib/examples";

export function Examples({ onPick }: { onPick: (text: string) => void }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-[0.85rem] text-muted-foreground">
      <span>Příklady:</span>
      {EXAMPLES.map((ex) => (
        <Button
          key={ex.label}
          variant="outline"
          size="xs"
          className="rounded-full bg-transparent px-2.5 text-[0.8rem] font-normal"
          onClick={() => onPick(ex.text)}
        >
          {ex.label}
        </Button>
      ))}
    </div>
  );
}
