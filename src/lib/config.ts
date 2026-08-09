import { env } from "./env";

export const config = {
  app: {
    name: "AI Research Agent",
    description: "AI-powered research agent and financial analysis tool",
    url: env.NEXT_PUBLIC_APP_URL,
  },
  api: {
    // OpenCode Zen — OpenAI-compatible. `big-pickle` is a reasoning model
    // (200k context / 160k input / 32k output, text-only).
    openCodeZen: {
      key: env.OPENCODE_API_KEY,
      baseUrl: env.OPENCODE_BASE_URL,
      model: "big-pickle",
    },
    langSearch: {
      key: env.LANGSEARCH_API_KEY,
      baseUrl: "https://api.langsearch.com/v1",
    },
    alphaVantage: {
      key: env.ALPHA_VANTAGE_API_KEY,
      baseUrl: "https://www.alphavantage.co",
    },
  },
  isDevelopment: process.env.NODE_ENV === "development",
  isProduction: process.env.NODE_ENV === "production",
};
