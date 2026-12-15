import fs from "node:fs";
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import dotenv from "dotenv";
import { defineConfig, type Plugin } from "vite";
import { VitePWA } from "vite-plugin-pwa";
import {
  handleHealth,
  handleToSinhala,
  handleTranscribe,
  handleTranslateAndSuggest,
  handleWarmup
} from "./lib/api/handlers.js";

function localApiPlugin(): Plugin {
  return {
    name: "local-api-dev-middleware",
    configureServer(server) {
      dotenv.config({ path: path.resolve(".env.local") });
      dotenv.config({ path: path.resolve(".env") });

      server.middlewares.use(async (req, res, next) => {
        const pathname = (req.url || "").split("?")[0] ?? "";
        if (pathname.startsWith("/vad/") && pathname.endsWith(".mjs")) {
          const assetFile = path.resolve("public", "vad", path.basename(pathname));
          if (fs.existsSync(assetFile)) {
            res.setHeader("Content-Type", "application/javascript; charset=utf-8");
            res.end(fs.readFileSync(assetFile));
            return;
          }
        }
        if (pathname === "/api/health") {
          await handleHealth(req, res);
          return;
        }
        if (pathname === "/api/warmup") {
          await handleWarmup(req, res);
          return;
        }
        if (pathname === "/api/transcribe") {
          await handleTranscribe(req, res);
          return;
        }
        if (pathname === "/api/translate-and-suggest") {
          await handleTranslateAndSuggest(req, res);
          return;
        }
        if (pathname === "/api/to-sinhala") {
          await handleToSinhala(req, res);
          return;
        }
        next();
      });
    }
  };
}

const isCapacitorBuild =
  process.env.VITE_CAPACITOR === "1" || process.env.VITE_CAPACITOR === "true";

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    localApiPlugin(),
    VitePWA({
      disable: isCapacitorBuild,
      registerType: "autoUpdate",
      includeAssets: ["favicon.svg", "apple-touch-icon.png"],
      manifest: {
        id: "/",
        name: "Sinhaline — Sinhala Live Translator",
        short_name: "Sinhaline",
        description:
          "Mobile-first Sinhala & Singlish live conversation translator for Sri Lanka",
        start_url: "/",
        scope: "/",
        display: "standalone",
        orientation: "portrait",
        theme_color: "#000000",
        background_color: "#000000",
        categories: ["travel", "utilities", "education"],
        icons: [
          {
            src: "pwa-192x192.png",
            sizes: "192x192",
            type: "image/png",
            purpose: "any"
          },
          {
            src: "pwa-512x512.png",
            sizes: "512x512",
            type: "image/png",
            purpose: "any"
          },
          {
            src: "pwa-maskable-512x512.png",
            sizes: "512x512",
            type: "image/png",
            purpose: "maskable"
          }
        ]
      },
      workbox: {
        globPatterns: ["**/*.{js,css,html,ico,png,svg,webmanifest,onnx,wasm,mjs}"],
        maximumFileSizeToCacheInBytes: 25 * 1024 * 1024,
        navigateFallback: "/index.html",
        navigateFallbackDenylist: [/^\/api\//],
        cleanupOutdatedCaches: true,
        clientsClaim: true,
        skipWaiting: true,
        runtimeCaching: [
          {
            urlPattern: ({ url }) => url.pathname.startsWith("/api/"),
            handler: "NetworkOnly"
          },
          {
            urlPattern: /^https:\/\/fonts\.googleapis\.com\/.*/i,
            handler: "StaleWhileRevalidate",
            options: {
              cacheName: "google-fonts-stylesheets"
            }
          },
          {
            urlPattern: /^https:\/\/fonts\.gstatic\.com\/.*/i,
            handler: "CacheFirst",
            options: {
              cacheName: "google-fonts-webfonts",
              expiration: {
                maxEntries: 20,
                maxAgeSeconds: 60 * 60 * 24 * 365
              },
              cacheableResponse: {
                statuses: [0, 200]
              }
            }
          }
        ]
      },
      devOptions: {
        enabled: false
      }
    })
  ]
});
