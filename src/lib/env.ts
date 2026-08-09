import { z } from "zod";

const defaultOpenCodeBaseUrl = "https://opencode.ai/zen/v1";

const envSchema = z.object({
  OPENCODE_API_KEY: z.string().min(1, "OPENCODE_API_KEY is required"),
  OPENCODE_BASE_URL: z.preprocess(
    (value) => (value === "" ? undefined : value),
    z.string().url().default(defaultOpenCodeBaseUrl)
  ),
  LANGSEARCH_API_KEY: z.string().min(1, "LANGSEARCH_API_KEY is required"),
  ALPHA_VANTAGE_API_KEY: z.string().min(1, "ALPHA_VANTAGE_API_KEY is required"),
  NEXT_PUBLIC_APP_URL: z.string().url().optional().default("http://localhost:3000"),
});

export const env = envSchema.parse({
  OPENCODE_API_KEY: process.env.OPENCODE_API_KEY,
  OPENCODE_BASE_URL: process.env.OPENCODE_BASE_URL,
  LANGSEARCH_API_KEY: process.env.LANGSEARCH_API_KEY,
  ALPHA_VANTAGE_API_KEY: process.env.ALPHA_VANTAGE_API_KEY,
  NEXT_PUBLIC_APP_URL: process.env.NEXT_PUBLIC_APP_URL,
});
