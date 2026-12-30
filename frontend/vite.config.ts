import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Derlenen dosyalar ../web klasörüne yazılır; server.py onları sunar.
// Geliştirirken: python server.py --no-browser  ve  npm run dev (API 8765'e yönlenir).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: "../web", emptyOutDir: true, assetsInlineLimit: 0 },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
