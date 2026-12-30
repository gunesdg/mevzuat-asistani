export type Madde = {
  id: string;
  madde: string;
  baslik: string;
  yonerge: string;
  ek: string;
  ozet: string;
  metin?: string;
};

export type Cevap = {
  soru: string;
  cevap: string;
  bulunamadi: boolean;
  bicim: "anlatarak" | "alinti" | "yok";
  dayanak: Madde[];
  diger: Madde[];
};

export type Durum =
  | { hazir: true; dokuman: number; madde: number; dil_modeli: boolean; dil_modeli_adi: string }
  | { hazir: false; hata: string };

/** Bu adreste Mevzuat Asistanı sunucusu değil başka bir uygulama çalışıyorsa fırlatılır. */
export class YanlisSunucu extends Error {}

export async function durum(): Promise<Durum> {
  const r = await fetch("/api/durum");
  const tur = r.headers.get("content-type") ?? "";
  if (!tur.includes("application/json")) throw new YanlisSunucu("Bu adreste Mevzuat Asistanı sunucusu çalışmıyor.");
  const d = await r.json();
  if (d?.uygulama !== "mevzuat-asistani") throw new YanlisSunucu("Bu adreste Mevzuat Asistanı sunucusu çalışmıyor.");
  return d;
}

export async function sor(soru: string, bicim: string): Promise<Cevap> {
  const r = await fetch("/api/sor", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ soru, bicim }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? "Sunucu cevap vermedi");
  return r.json();
}

export async function madde(id: string): Promise<Madde> {
  const r = await fetch(`/api/madde/${encodeURIComponent(id)}`);
  if (!r.ok) throw new Error("Madde bulunamadı");
  return r.json();
}
