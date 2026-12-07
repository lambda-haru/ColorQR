import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const certDir = path.resolve(import.meta.dirname, "../.certs");
const keyPath = path.join(certDir, "key.pem");
const certPath = path.join(certDir, "cert.pem");
const confPath = path.join(certDir, "openssl-san.cnf");

function getLanIpv4Addresses() {
  const ifaces = os.networkInterfaces();
  const ips = [];
  for (const entries of Object.values(ifaces)) {
    if (!entries) continue;
    for (const info of entries) {
      if (info.family === "IPv4" && !info.internal) {
        ips.push(info.address);
      }
    }
  }
  return Array.from(new Set(ips));
}

function main() {
  fs.mkdirSync(certDir, { recursive: true });
  const lanIps = getLanIpv4Addresses();

  const sanEntries = [
    "DNS.1 = localhost",
    "IP.1 = 127.0.0.1",
    ...lanIps.map((ip, idx) => `IP.${idx + 2} = ${ip}`),
  ].join("\n");

  const cnf = `[req]
default_bits = 2048
prompt = no
default_md = sha256
x509_extensions = v3_req
distinguished_name = dn

[dn]
CN = ColorQR Local Dev

[v3_req]
basicConstraints = CA:FALSE
subjectAltName = @alt_names
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth

[alt_names]
${sanEntries}
`;

  fs.writeFileSync(confPath, cnf, "utf8");
  execFileSync(
    "openssl",
    [
      "req",
      "-x509",
      "-nodes",
      "-days",
      "365",
      "-newkey",
      "rsa:2048",
      "-keyout",
      keyPath,
      "-out",
      certPath,
      "-config",
      confPath,
    ],
    { stdio: "inherit" },
  );

  console.log("\n[ColorQR HTTPS] Self-signed SAN certificate generated in web/.certs/");
  console.log("  Local:      https://localhost:5173/");
  if (lanIps.length > 0) {
    for (const ip of lanIps) {
      console.log(`  Smartphone: https://${ip}:5173/`);
    }
  } else {
    console.log("  Smartphone: https://<your-PC-LAN-IP>:5173/");
  }
  console.log("  (Accept the self-signed certificate warning on your phone browser once to enable camera access.)\n");
}

main();
