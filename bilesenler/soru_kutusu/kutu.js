// Soru kutusu davranışı (Streamlit components v2, derleme adımı yok).
//
// Python'dan gelen data:
//   { placeholder, modes: [{id, label, hint, disabled}], mode }
// Python'a giden değerler:
//   setStateValue("mode", id)                 -> seçili yanıt biçimi (kalıcı)
//   setTriggerValue("submit", {text, mode})   -> gönderilen soru (tek seferlik)
//
// Streamlit bu işlevi her yeniden çalıştırmada aynı DOM ile tekrar
// çağırabilir. Bu yüzden olay dinleyicileri her çağrıda AbortController ile
// yeniden bağlanır; önceki çağrının dinleyicileri önce kaldırılır.

const KAPALI_YUKSEKLIK = 52;
const EN_FAZLA_METIN = 200;

function koyuMu(host) {
  const bg = getComputedStyle(host).getPropertyValue("--st-background-color").trim();
  const m = bg.match(/^#([0-9a-f]{6})$/i);
  if (!m) return false;
  const n = parseInt(m[1], 16);
  const lum = (0.2126 * ((n >> 16) & 255) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255)) / 255;
  return lum < 0.45;
}

export default function (component) {
  const { data, parentElement, setStateValue, setTriggerValue } = component;
  const root = parentElement;
  const form = root.querySelector(".kutu");
  if (!form) return undefined;

  if (form._kontrol) form._kontrol.abort();
  const kontrol = new AbortController();
  form._kontrol = kontrol;
  const sinyal = { signal: kontrol.signal };

  const host = root.host || root;
  const ta = root.querySelector(".metin");
  const openFace = root.querySelector(".kapali-yuz");
  const placeholderEl = root.querySelector(".kapali-yer-tutucu");
  const send = root.querySelector(".gonder");
  const modeBtn = root.querySelector(".mod-dugmesi");
  const modeLabel = root.querySelector(".mod-etiketi");
  const list = root.querySelector(".mod-listesi");
  const toolbar = root.querySelector(".arac-cubugu");

  const veri = data || {};
  const modes = Array.isArray(veri.modes) ? veri.modes : [];
  const placeholder = veri.placeholder || "Sorunuzu yazın…";
  const kullanilabilir = (id) => modes.some((x) => x.id === id && !x.disabled);

  // Yerel seçim (form.dataset.mode) Python'dan gelenden önce gelir; ancak
  // artık kullanılamıyorsa (ör. Ollama kapandı) ilk uygun seçeneğe düşer.
  let mode = form.dataset.mode || veri.mode || "";
  if (!kullanilabilir(mode)) mode = kullanilabilir(veri.mode) ? veri.mode : (modes.find((x) => !x.disabled) || {}).id || "";
  form.dataset.mode = mode;

  host.setAttribute("data-tema", koyuMu(host) ? "koyu" : "acik");
  ta.placeholder = placeholder;
  placeholderEl.textContent = placeholder;
  if (!form.dataset.state) form.dataset.state = "kapali";

  // --- yükseklik: içerik kadar, yay eğrisiyle --------------------------------
  function olc() {
    if (form.dataset.state !== "acik") {
      form.style.height = KAPALI_YUKSEKLIK + "px";
      return;
    }
    ta.style.height = "auto";
    const textH = Math.min(ta.scrollHeight, EN_FAZLA_METIN);
    ta.style.height = textH + "px";
    form.style.height = textH + toolbar.offsetHeight + 2 + "px";
  }

  function ac() {
    if (form.dataset.state === "acik") return;
    form.dataset.state = "acik";
    olc();
    ta.focus({ preventScroll: true });
  }

  function kapat() {
    if (ta.value.trim()) return; // yazılmış bir şey varsa açık kalsın
    listeKapat();
    form.dataset.state = "kapali";
    olc();
  }

  function guncelle() {
    send.disabled = !ta.value.trim();
    olc();
  }

  // --- yanıt biçimi seçici ---------------------------------------------------
  function etiketYaz() {
    const m = modes.find((x) => x.id === mode);
    modeLabel.textContent = m ? m.label : "";
    modeBtn.setAttribute("aria-label", m ? `Yanıt biçimi: ${m.label}` : "Yanıt biçimi");
    modeBtn.parentElement.hidden = modes.length === 0;
  }

  function secenekler() {
    return Array.from(list.querySelectorAll('li:not([aria-disabled="true"])'));
  }

  function listeCiz() {
    list.textContent = "";
    modes.forEach((m) => {
      const li = document.createElement("li");
      li.setAttribute("role", "option");
      li.tabIndex = m.disabled ? -1 : 0;
      li.dataset.id = m.id;
      li.setAttribute("aria-selected", String(m.id === mode));
      if (m.disabled) li.setAttribute("aria-disabled", "true");
      const ad = document.createElement("span");
      ad.textContent = m.label;
      li.appendChild(ad);
      if (m.hint) {
        const aciklama = document.createElement("small");
        aciklama.textContent = m.hint;
        li.appendChild(aciklama);
      }
      list.appendChild(li);
    });
  }

  function sec(id) {
    if (!kullanilabilir(id)) return;
    mode = id;
    form.dataset.mode = mode;
    etiketYaz();
    listeKapat();
    setStateValue("mode", mode);
    ta.focus({ preventScroll: true });
  }

  function listeAc() {
    listeCiz();
    list.hidden = false;
    form.style.overflow = "visible"; // liste kutunun üstüne taşar
    modeBtn.setAttribute("aria-expanded", "true");
    const sel = list.querySelector('li[aria-selected="true"]') || secenekler()[0];
    if (sel) sel.focus();
  }

  function listeKapat() {
    if (list.hidden) return;
    list.hidden = true;
    form.style.overflow = "";
    modeBtn.setAttribute("aria-expanded", "false");
  }

  // --- gönderim --------------------------------------------------------------
  function gonder() {
    const text = ta.value.trim();
    if (!text) return;
    setTriggerValue("submit", { text, mode });
    ta.value = "";
    guncelle();
  }

  // --- olaylar ---------------------------------------------------------------
  openFace.addEventListener("click", ac, sinyal);
  ta.addEventListener("focus", ac, sinyal);
  ta.addEventListener("input", guncelle, sinyal);
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); gonder(); }
    else if (e.key === "Escape") { e.preventDefault(); ta.blur(); kapat(); }
  }, sinyal);
  form.addEventListener("submit", (e) => { e.preventDefault(); gonder(); }, sinyal);
  modeBtn.addEventListener("click", () => (list.hidden ? listeAc() : listeKapat()), sinyal);
  list.addEventListener("click", (e) => {
    const li = e.target.closest("li");
    if (li) sec(li.dataset.id);
  }, sinyal);
  list.addEventListener("keydown", (e) => {
    const items = secenekler();
    const i = items.indexOf(e.target.closest("li"));
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); if (i >= 0) sec(items[i].dataset.id); }
    else if (e.key === "ArrowDown") { e.preventDefault(); items[(i + 1) % items.length]?.focus(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); items[(i - 1 + items.length) % items.length]?.focus(); }
    else if (e.key === "Escape") { e.preventDefault(); listeKapat(); modeBtn.focus(); }
  }, sinyal);
  form.addEventListener("focusout", (e) => {
    if (!form.contains(e.relatedTarget)) { listeKapat(); kapat(); }
  }, sinyal);

  let gozlemci = null;
  if (typeof ResizeObserver !== "undefined") {
    gozlemci = new ResizeObserver(() => { if (form.dataset.state === "acik") olc(); });
    gozlemci.observe(toolbar);
  }

  etiketYaz();
  guncelle();

  return () => {
    kontrol.abort();
    if (gozlemci) gozlemci.disconnect();
  };
}
