/**
 * Soru kutusu: 21st.dev "AI chat input" (@jahed) bileşeninin görünüm ve
 * davranışından React + Tailwind ile yeniden kuruldu.
 *
 * Kapalıyken hap biçiminde tek satır ve sağda siyah yuvarlak düğme; tıklanınca
 * yay eğrisiyle büyüyen beyaz kart, altta cevap biçimi seçici ve gönder düğmesi.
 * Orijinaldeki model seçicinin yerini "Anlatarak / Alıntı" seçimi aldı;
 * mikrofon, dosya ekleme ve efor düğmeleri bu uygulamada karşılığı olmadığı için yok.
 */
import { AnimatePresence, motion } from "motion/react";
import { ArrowUp, BookOpenText, Check, ChevronDown, Quote } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

export type Bicim = { id: string; ad: string; aciklama: string; kapali?: boolean };

type Props = {
  placeholder: string;
  bicimler: Bicim[];
  bicim: string;
  onBicim: (id: string) => void;
  onGonder: (metin: string) => void;
  mesgul?: boolean;
  /** Sohbet başladıysa kutu hep açık durur (ekranın altında). */
  hepAcik?: boolean;
};

const YAY = { type: "spring", stiffness: 380, damping: 34, mass: 0.9 } as const;

export default function AIChatInput({ placeholder, bicimler, bicim, onBicim, onGonder, mesgul, hepAcik }: Props) {
  const [acik, setAcik] = useState(!!hepAcik);
  const [metin, setMetin] = useState("");
  const [liste, setListe] = useState(false);
  const kutu = useRef<HTMLDivElement>(null);
  const alan = useRef<HTMLTextAreaElement>(null);
  const secili = bicimler.find((b) => b.id === bicim) ?? bicimler[0];

  useEffect(() => { if (hepAcik) setAcik(true); }, [hepAcik]);

  // Metin alanı içeriği kadar uzar (en fazla ~6 satır)
  useLayoutEffect(() => {
    const t = alan.current;
    if (!t) return;
    t.style.height = "auto";
    t.style.height = Math.min(t.scrollHeight, 168) + "px";
  }, [metin, acik]);

  // Dışarı tıklanınca: liste kapanır; kutu boşsa hap hâline döner
  useEffect(() => {
    const f = (e: PointerEvent) => {
      if (kutu.current && !kutu.current.contains(e.target as Node)) {
        setListe(false);
        if (!metin.trim() && !hepAcik) setAcik(false);
      }
    };
    document.addEventListener("pointerdown", f);
    return () => document.removeEventListener("pointerdown", f);
  }, [metin, hepAcik]);

  const ac = () => {
    setAcik(true);
    requestAnimationFrame(() => alan.current?.focus());
  };

  const gonder = () => {
    const s = metin.trim();
    if (!s || mesgul) return;
    onGonder(s);
    setMetin("");
    setListe(false);
  };

  return (
    <motion.div
      ref={kutu}
      layout
      transition={YAY}
      className={
        "relative mx-auto bg-white text-ink shadow-[0_1px_2px_rgba(0,0,0,.06),0_10px_30px_rgba(60,20,40,.10)] " +
        "ring-1 ring-black/[.06] " +
        (acik ? "w-full max-w-[680px] rounded-[28px]" : "w-[min(360px,100%)] rounded-full")
      }
      style={{ borderRadius: acik ? 28 : 999 }}
    >
      <AnimatePresence initial={false} mode="popLayout">
        {!acik ? (
          <motion.button
            key="kapali"
            layout="position"
            type="button"
            onClick={ac}
            aria-label="Soru kutusunu aç"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0, transition: { duration: 0.08 } }}
            className="flex h-12 w-full cursor-text items-center gap-3 pl-5 pr-1.5 text-left"
          >
            <span className="flex-1 truncate text-[15px] text-ink-3">{placeholder}</span>
            <span className="grid size-9 place-items-center rounded-full bg-ink text-white">
              <ArrowUp className="size-[18px]" strokeWidth={2} aria-hidden />
            </span>
          </motion.button>
        ) : (
          <motion.form
            key="acik"
            layout="position"
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0, transition: { delay: 0.05, duration: 0.22, ease: [0.22, 1, 0.36, 1] } }}
            exit={{ opacity: 0, transition: { duration: 0.08 } }}
            onSubmit={(e) => { e.preventDefault(); gonder(); }}
            className="flex flex-col"
          >
            <label htmlFor="soru" className="sr-only">Soru</label>
            <textarea
              id="soru"
              ref={alan}
              rows={2}
              value={metin}
              autoFocus={!hepAcik}
              placeholder={placeholder}
              enterKeyHint="send"
              onChange={(e) => setMetin(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); gonder(); }
                if (e.key === "Escape" && !metin.trim() && !hepAcik) setAcik(false);
              }}
              className="block min-h-[56px] w-full resize-none bg-transparent px-5 pt-4 pb-1 text-[16px] leading-6 text-ink outline-none placeholder:text-ink-3"
            />
            <div className="flex items-center gap-2 px-3 pb-3 pt-1">
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setListe((v) => !v)}
                  aria-haspopup="listbox"
                  aria-expanded={liste}
                  aria-label={`Cevap biçimi: ${secili?.ad}`}
                  className="flex h-9 items-center gap-2 rounded-full px-3 text-[14px] font-medium text-ink-2 transition-colors duration-150 hover:bg-black/[.05] hover:text-ink"
                >
                  {secili?.id === "alinti"
                    ? <Quote className="size-4" strokeWidth={1.75} aria-hidden />
                    : <BookOpenText className="size-4" strokeWidth={1.75} aria-hidden />}
                  {secili?.ad}
                  <ChevronDown className={"size-3.5 opacity-60 transition-transform duration-150 " + (liste ? "rotate-180" : "")} aria-hidden />
                </button>
                <AnimatePresence>
                  {liste && (
                    <motion.ul
                      role="listbox"
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: 6, transition: { duration: 0.1 } }}
                      transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
                      className="absolute bottom-[calc(100%+8px)] left-0 z-20 w-72 rounded-2xl bg-white p-1.5 shadow-[0_12px_32px_rgba(0,0,0,.14)] ring-1 ring-black/[.06]"
                    >
                      {bicimler.map((b) => (
                        <li key={b.id}>
                          <button
                            type="button"
                            role="option"
                            aria-selected={b.id === bicim}
                            disabled={b.kapali}
                            onClick={() => { onBicim(b.id); setListe(false); alan.current?.focus(); }}
                            className="flex w-full items-start gap-3 rounded-xl px-3 py-2.5 text-left transition-colors duration-150 enabled:hover:bg-black/[.04] disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            <span className="mt-0.5 text-ink-2">
                              {b.id === "alinti" ? <Quote className="size-4" strokeWidth={1.75} /> : <BookOpenText className="size-4" strokeWidth={1.75} />}
                            </span>
                            <span className="flex-1">
                              <span className="block text-[14px] font-medium">{b.ad}</span>
                              <span className="block text-[12px] leading-4 text-ink-3">{b.aciklama}</span>
                            </span>
                            {b.id === bicim && <Check className="mt-0.5 size-4 text-ink" aria-hidden />}
                          </button>
                        </li>
                      ))}
                    </motion.ul>
                  )}
                </AnimatePresence>
              </div>
              <span className="ml-auto hidden text-[12px] text-ink-3 sm:inline">Enter ile gönder · Shift+Enter yeni satır</span>
              <button
                type="submit"
                disabled={!metin.trim() || mesgul}
                aria-label="Soruyu gönder"
                className="ml-auto grid size-11 shrink-0 place-items-center rounded-full bg-ink text-white transition-[transform,opacity] duration-150 active:scale-95 disabled:opacity-25 sm:ml-0"
              >
                <ArrowUp className="size-5" strokeWidth={2} aria-hidden />
              </button>
            </div>
          </motion.form>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
