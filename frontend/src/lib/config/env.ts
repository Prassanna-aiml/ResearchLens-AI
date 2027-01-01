import { z } from "zod";

export const apiBase = z
  .string()
  .regex(/^\/(?!\/)[\w/-]*$/)
  .parse(import.meta.env.VITE_API_BASE_PATH ?? "/api/v1")
  .replace(/\/$/, "");
