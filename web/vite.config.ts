import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";

const certDir = path.resolve(import.meta.dirname, ".certs");
const keyPath = path.join(certDir, "key.pem");
const certPath = path.join(certDir, "cert.pem");
const hasCert = fs.existsSync(keyPath) && fs.existsSync(certPath);

export default defineConfig({
  base: process.env.VITE_BASE ?? "./",
  server: {
    host: true,
    port: 5173,
    // Empty proxy object forces Vite to use node:https (HTTP/1.1 TLS) instead of
    // node:http2, avoiding iOS Safari's NSURLErrorNetworkConnectionLost on self-signed certs.
    proxy: hasCert ? {} : undefined,
    https: hasCert
      ? {
          key: fs.readFileSync(keyPath),
          cert: fs.readFileSync(certPath),
        }
      : undefined,
  },
  preview: {
    host: true,
    port: 4173,
    proxy: hasCert ? {} : undefined,
    https: hasCert
      ? {
          key: fs.readFileSync(keyPath),
          cert: fs.readFileSync(certPath),
        }
      : undefined,
  },
  worker: {
    format: "es",
  },
});
