// Optional: production build of the landing page only.
//   npx vite build -c vite.landing.config.ts
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist-landing", rollupOptions: { input: "landing.html" } },
});
