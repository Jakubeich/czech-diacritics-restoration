import { DiacriticsApp } from "@/components/DiacriticsApp";

export default function Home() {
  return (
    <main className="mx-auto max-w-[820px] px-5 pt-12 pb-8">
      <header>
        <h1 className="mb-1.5 text-[2rem] font-bold tracking-tight">Doplňování diakritiky</h1>
        <p className="mb-7 max-w-[60ch] text-muted-foreground">
          Napište český text bez háčků a čárek. Neuronová síť pro každé písmeno rozhodne, jestli zůstane,
          nebo dostane čárku, háček či kroužek.
        </p>
      </header>

      <DiacriticsApp />

      <footer className="mt-7 text-center text-[0.8rem] text-muted-foreground">
        Semestrální projekt do předmětu Neuronové sítě · modely BiLSTM a Transformer nad znaky · trénováno na Wikipedii,
        titulcích, zprávách, webu, právu a přednáškách · rozhodčí RobeCzech (ÚFAL) ·{" "}
        <a href="/docs" className="underline underline-offset-2 hover:text-foreground">
          API
        </a>
      </footer>
    </main>
  );
}
