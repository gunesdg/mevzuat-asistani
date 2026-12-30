import { motion } from "motion/react";
import { ArrowUpRight, BookOpenText } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { durum as durumGetir, sor, YanlisSunucu, type Cevap, type Durum } from "./api";
import AIChatInput, { type Bicim } from "./components/AIChatInput";
import CevapKarti from "./components/CevapKarti";
import MaddePenceresi from "./components/MaddePenceresi";

const ORNEKLER = [
  "Yazılım mühendisliği öğrencisi ne zaman staj yapar?",
  "Meslek yüksekokulunda staj kaç iş günü?",
  "Bütünleme sınavından alınan not nasıl değerlendirilir?",
  "Kurum içi yatay geçiş için not ortalaması kaç olmalı?",
  "Yaz öğretiminde en fazla kaç ders alınabilir?",
];

type Mesaj = { soru: string; cevap?: Cevap; hata?: string };

export default function App() {
  const [durum, setDurum] = useState<Durum | null>(null);
  const [bicim, setBicim] = useState("anlatarak");
  const [mesajlar, setMesajlar] = useState<Mesaj[]>([]);
  const [mesgul, setMesgul] = useState(false);
  const [acikMadde, setAcikMadde] = useState<string | null>(null);
  const son = useRef<HTMLDivElement>(null);
  const kapatMadde = useCallback(() => setAcikMadde(null), []);

  // Sunucu ilk açılışta modeli yüklerken "hazırlanıyor" görünür; hazır olunca durum gelir
  useEffect(() => {
    let iptal = false;
    const dene = () =>
      durumGetir()
        .then((d) => {
          if (iptal) return;
          setDurum(d);
          if (d.hazir && !d.dil_modeli) setBicim("alinti");
        })
        .catch((e) => {
          if (iptal) return;
          if (e instanceof YanlisSunucu) setDurum({ hazir: false, hata: "Bu adreste Mevzuat Asistanı çalışmıyor. Terminalde python server.py komutunun yazdığı adresi açın." });
          else setTimeout(dene, 1500);
        });
    dene();
    return () => { iptal = true; };
  }, []);

  useEffect(() => { son.current?.scrollIntoView({ behavior: "smooth", block: "start" }); }, [mesajlar.length]);

  const dilModeli = durum?.hazir ? durum.dil_modeli : false;
  const modelAdi = durum?.hazir ? durum.dil_modeli_adi : "gemma3:4b";
  const bicimler: Bicim[] = [
    { id: "anlatarak", ad: "Anlatarak", kapali: !dilModeli,
      aciklama: dilModeli ? "Bulunan maddelerden kısa ve samimi bir cevap yazar." : `Ollama ve ${modelAdi} kurulunca açılır.` },
    { id: "alinti", ad: "Alıntı", aciklama: "Maddenin kendi cümlelerini gösterir." },
  ];

  const gonder = useCallback(async (soru: string) => {
    setMesgul(true);
    setMesajlar((m) => [...m, { soru }]);
    try {
      const cevap = await sor(soru, bicim);
      setMesajlar((m) => m.map((x, i) => (i === m.length - 1 ? { ...x, cevap } : x)));
    } catch (e) {
      setMesajlar((m) => m.map((x, i) => (i === m.length - 1 ? { ...x, hata: String((e as Error).message ?? e) } : x)));
    } finally {
      setMesgul(false);
    }
  }, [bicim]);

  const sohbet = mesajlar.length > 0;
  const kutu = (
    <AIChatInput
      placeholder="Mevzuata sor…"
      bicimler={bicimler}
      bicim={bicim}
      onBicim={setBicim}
      onGonder={gonder}
      mesgul={mesgul || !durum?.hazir}
      hepAcik={sohbet}
    />
  );

  return (
    <>
      <div className="safak" data-sohbet={sohbet ? "1" : "0"} aria-hidden />

      <header className="mx-auto flex w-full max-w-[1120px] items-center justify-between px-6 py-5 sm:px-8">
        <button onClick={() => setMesajlar([])} className="flex items-center gap-2.5" aria-label="Baştan başla">
          <span className="grid size-8 place-items-center rounded-[10px] bg-ink">
            <BookOpenText className="size-[18px] text-white" strokeWidth={1.75} aria-hidden />
          </span>
          <span className="text-[15px] font-semibold tracking-normal">Mevzuat Asistanı</span>
        </button>
        <span className="hidden text-[13px] text-ink-2 sm:inline">İstanbul Gedik Üniversitesi</span>
      </header>

      {!sohbet ? (
        <main className="mx-auto flex min-h-[calc(100dvh-76px)] w-full max-w-[760px] flex-col items-center px-5 pb-16 pt-[12vh] text-center">
          <motion.h1
            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
            className="font-serif text-[40px] font-normal leading-[1.06] tracking-[-0.02em] text-ink sm:text-[60px]"
          >
            Yönetmelikte ne yazıyor?<br />Kısaca sor.
          </motion.h1>
          <p className="mt-5 max-w-[36rem] text-balance text-[17px] leading-[1.6] text-ink-2">
            {durum?.hazir ? `${durum.dokuman} yönetmelik ve yönergeye` : "Üniversitenin yönetmelik ve yönergelerine"} bakıp kısa bir cevap verir,
            dayandığı maddeyi de gösterir. Mevzuatta yoksa tahmin yürütmez, bulamadım der.
          </p>

          <div className="mt-10 w-full">{kutu}</div>

          <div className="mt-6 flex max-w-[680px] flex-wrap justify-center gap-2">
            {ORNEKLER.map((q) => (
              <button key={q} type="button" disabled={!durum?.hazir} onClick={() => gonder(q)}
                className="inline-flex min-h-9 items-center gap-1.5 rounded-[18px] bg-white/60 px-3.5 py-1.5 text-left text-[14px] leading-5 text-ink ring-1 ring-black/[.05] transition-colors duration-150 hover:bg-white/90 disabled:opacity-50">
                {q}
                <ArrowUpRight className="size-3.5 shrink-0 text-ink-3" aria-hidden />
              </button>
            ))}
          </div>

          <p className="mt-auto pt-12 text-[13px] text-ink-2">
            {!durum && "Hazırlanıyor… ilk açılışta arama modeli yükleniyor."}
            {durum && !durum.hazir && durum.hata}
            {durum?.hazir && !durum.dil_modeli &&
              `Şu an cevaplar yönergeden alıntı. Anlatarak cevap için Ollama ile ${durum.dil_modeli_adi} çalışmalı.`}
          </p>
        </main>
      ) : (
        <>
          <main className="mx-auto w-full max-w-[720px] px-5 pb-48 pt-4 sm:px-6">
            {mesajlar.map((m, i) => (
              <section key={i} ref={i === mesajlar.length - 1 ? son : undefined} className="scroll-mt-6 pt-6">
                <div className="flex justify-end">
                  <p className="max-w-[85%] rounded-[20px] rounded-br-md bg-white/75 px-4 py-2.5 text-[16px] leading-6 text-ink ring-1 ring-black/[.04]">
                    {m.soru}
                  </p>
                </div>
                <div className="mt-4">
                  {m.cevap ? (
                    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}>
                      <CevapKarti c={m.cevap} onAc={setAcikMadde} />
                    </motion.div>
                  ) : m.hata ? (
                    <p className="rounded-[24px] bg-white/80 p-6 text-ink-2">Bir sorun çıktı: {m.hata}</p>
                  ) : (
                    <div className="flex items-center gap-3 rounded-[24px] bg-white/70 px-6 py-5 text-[15px] text-ink-2" aria-live="polite">
                      <span className="size-4 animate-spin rounded-full border-2 border-ink/15 border-t-ink/60" aria-hidden />
                      Yönetmeliklere bakıyorum…
                    </div>
                  )}
                </div>
              </section>
            ))}
          </main>
          <div className="fixed inset-x-0 bottom-0 z-40 px-4 pb-5 pt-10 sm:pb-8"
            style={{ background: "linear-gradient(180deg, rgba(240,196,214,0) 0%, rgba(240,196,214,.55) 45%)" }}>
            {kutu}
          </div>
        </>
      )}

      <MaddePenceresi id={acikMadde} onKapat={kapatMadde} />
    </>
  );
}
