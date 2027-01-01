import tailwindcss from "@tailwindcss/vite";
import evaluation from "./tooling/evaluation.ts";

import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const { BACKEND_PROXY_TARGET = "http://127.0.0.1:8000" } = loadEnv(
    mode,
    process.cwd(),
    "BACKEND_",
  );
  const proxy = { "/api/v1": { target: BACKEND_PROXY_TARGET } };
  return {
    plugins: [react(), tailwindcss(), evaluation()],
    server: {
      proxy,
      fs: {
        deny: [
          "**/.env",
          "**/.env.*",
          "**/*.{crt,pem}",
          "**/.git/**",
          "**/evaluation/{datasets,reports,results,runs}/**",
          "**/backend/**",
        ],
      },
    },
    preview: { proxy },
  };
});
