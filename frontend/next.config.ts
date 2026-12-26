import path from "node:path";
import type { NextConfig } from "next";

// Adresa FastAPI backendu (app/server.py). Next.js na ni přeposílá volání API,
// takže prohlížeč mluví jen s jedním serverem a není potřeba řešit CORS.
const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  // Kořen projektu je tato složka (jinak Next.js hledá lockfile výš v adresářích).
  turbopack: { root: path.resolve(__dirname) },
  devIndicators: false,
  // Samostatný balíček pro Docker (deploy/frontend.Dockerfile).
  output: process.env.NEXT_OUTPUT === "standalone" ? "standalone" : undefined,
  async rewrites() {
    return [
      { source: "/restore", destination: `${BACKEND_URL}/restore` },
      { source: "/api/models", destination: `${BACKEND_URL}/api/models` },
      { source: "/api/suggest", destination: `${BACKEND_URL}/api/suggest` },
      { source: "/docs", destination: `${BACKEND_URL}/docs` },
      { source: "/openapi.json", destination: `${BACKEND_URL}/openapi.json` },
    ];
  },
};

export default nextConfig;
