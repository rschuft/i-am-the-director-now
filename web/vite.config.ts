import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Built once into web/dist and served by the loopback FastAPI app; no dev server at runtime.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
