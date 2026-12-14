import { defineConfig } from "vite";

export default defineConfig({
  build: {
    // main.ts uses top-level await for RAPIER.init()
    target: "esnext",
  },
});
