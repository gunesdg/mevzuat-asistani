import { ChevronDown } from "lucide-react";
import { useState } from "react";
import type { Cevap, Madde } from "../api";

function Etiket({ m, onAc }: { m: Madde; onAc: (id: string) => void }) {
  return (
    <button
      type="button"
      onClick={() => onAc(m.id)}
      title={[m.yonerge, m.ek].filter(Boolean).join(" › ")}
      className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#f6efe6] px-2.5 text-[13px] text-ink ring-1 ring-black/[.06] transition-colors duration-150 hover:bg-[#efe5d8]"
    >
      <span className="font-medium tabular-nums">{m.madde}</span>
      {m.baslik && <span className="max-w-[34ch] truncate text-ink-2">{m.baslik}</span>}
    </button>
  );
}

/** Yönerge adı bir kez, ek(ler) yanına: "Mühendislik Fakültesi Staj Yönergesi › Ek 8: …" */
function yer(maddeler: Madde[]) {
  const map = new Map<string, string[]>();
  for (const m of maddeler) {
    const ekler = map.get(m.yonerge) ?? [];
    if (m.ek && !ekler.includes(m.ek)) ekler.push(m.ek);
    map.set(m.yonerge, ekler);
  }
  return [...map].map(([y, ekler]) => [y, ...ekler].join(" › ")).join(" · ");
}

export default function CevapKarti({ c, onAc }: { c: Cevap; onAc: (id: string) => void }) {
  const [diger, setDiger] = useState(false);
  const liste = c.bulunamadi ? c.diger.slice(0, 3) : c.diger;
  return (
    <article className="rounded-[24px] bg-[#fffdfa]/95 p-6 shadow-[0_1px_2px_rgba(0,0,0,.05),0_12px_32px_rgba(60,20,40,.08)] ring-1 ring-black/[.04] sm:p-7">
      {c.bicim === "alinti" && <p className="mb-2 text-[13px] text-ink-3">Yönergede şöyle yazıyor</p>}
      <p className={"font-serif text-ink " + (c.bulunamadi ? "text-[18px] leading-[1.6] text-ink-2" : "text-[20px] leading-[1.6]")}>
        {c.cevap}
      </p>
      {c.bulunamadi && <p className="mt-2 text-[14px] text-ink-3">Bölümün ya da birimin adını ekleyerek tekrar sorabilirsin.</p>}

      {c.dayanak.length > 0 && (
        <div className="mt-5">
          <div className="flex flex-wrap gap-2">
            {c.dayanak.map((m) => <Etiket key={m.id} m={m} onAc={onAc} />)}
          </div>
          <p className="mt-2 text-[13px] leading-5 text-ink-3">{yer(c.dayanak)}</p>
        </div>
      )}

      {liste.length > 0 && (
        <div className="mt-5 border-t border-black/[.06] pt-3">
          <button type="button" onClick={() => setDiger((v) => !v)} aria-expanded={diger}
            className="flex items-center gap-1.5 text-[14px] text-ink-2 transition-colors hover:text-ink">
            <ChevronDown className={"size-4 transition-transform duration-150 " + (diger ? "rotate-180" : "")} />
            {c.bulunamadi ? "En yakın maddeler" : "Diğer ilgili maddeler"}
          </button>
          {diger && (
            <ul className="mt-3 space-y-3">
              {liste.map((m) => (
                <li key={m.id}>
                  <button type="button" onClick={() => onAc(m.id)} className="text-left">
                    <span className="text-[14px] font-medium text-ink underline decoration-black/20 underline-offset-4 hover:decoration-black/60">
                      {[m.madde, m.baslik].filter(Boolean).join(" · ")}
                    </span>
                    <span className="mt-0.5 block text-[13px] leading-5 text-ink-3">{[m.yonerge, m.ek].filter(Boolean).join(" › ")}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </article>
  );
}
