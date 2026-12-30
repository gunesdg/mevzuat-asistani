import { AnimatePresence, motion } from "motion/react";
import { X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { madde as maddeGetir, type Madde } from "../api";

/** Madde etiketine tıklayınca açılan pencere: yönerge, ek ve maddenin tam metni. */
export default function MaddePenceresi({ id, onKapat }: { id: string | null; onKapat: () => void }) {
  const [veri, setVeri] = useState<Madde | null>(null);
  const [hata, setHata] = useState("");
  const kapat = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!id) return;
    setVeri(null); setHata("");
    maddeGetir(id).then(setVeri).catch((e) => setHata(String(e.message ?? e)));
    const f = (e: KeyboardEvent) => e.key === "Escape" && onKapat();
    window.addEventListener("keydown", f);
    requestAnimationFrame(() => kapat.current?.focus());
    return () => window.removeEventListener("keydown", f);
  }, [id, onKapat]);

  return (
    <AnimatePresence>
      {id && (
        <motion.div
          className="fixed inset-0 z-50 flex items-end justify-center bg-ink/30 p-0 sm:items-center sm:p-6"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
          transition={{ duration: 0.18 }}
          onClick={onKapat}
        >
          <motion.div
            role="dialog" aria-modal="true" aria-labelledby="madde-baslik"
            onClick={(e) => e.stopPropagation()}
            initial={{ y: 24, opacity: 0 }} animate={{ y: 0, opacity: 1 }} exit={{ y: 16, opacity: 0 }}
            transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
            className="max-h-[85vh] w-full max-w-[680px] overflow-y-auto rounded-t-[24px] bg-[#fffdfa] p-6 shadow-[0_24px_60px_rgba(0,0,0,.18)] sm:rounded-[24px] sm:p-8"
          >
            <div className="flex items-start gap-4">
              <div className="flex-1">
                <p className="text-[13px] leading-5 text-ink-3">
                  {veri ? [veri.yonerge, veri.ek].filter(Boolean).join(" › ") : " "}
                </p>
                <h2 id="madde-baslik" className="mt-1 text-[15px] font-medium">
                  {veri ? [veri.madde, veri.baslik].filter(Boolean).join(" · ") : "Madde yükleniyor"}
                </h2>
              </div>
              <button ref={kapat} onClick={onKapat} aria-label="Kapat"
                className="grid size-9 place-items-center rounded-full text-ink-2 transition-colors hover:bg-black/[.06]">
                <X className="size-[18px]" />
              </button>
            </div>
            {hata && <p className="mt-6 text-ink-2">{hata}</p>}
            {veri?.metin && (
              <p className="mt-6 whitespace-pre-line font-serif text-[18px] leading-[1.7] text-ink">{veri.metin}</p>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
