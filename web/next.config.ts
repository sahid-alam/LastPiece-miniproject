import type { NextConfig } from "next";

// The Python API (api/server.py) owns all data. Proxying /api through Next
// keeps the browser on one origin: no CORS, and phones on the same Wi-Fi
// only need the Next port.
const API_URL = process.env.LASTPIECE_API_URL ?? "http://127.0.0.1:8410";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    // npm scripts run from web/. Without this, a stray package-lock.json
    // higher up the disk can be mistaken for the workspace root.
    root: process.cwd(),
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/api/:path*` }];
  },
};

export default nextConfig;
