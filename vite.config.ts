import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const V2_OUT = process.env.DODGEBALL_OUTPUTS_DIR || path.resolve(__dirname, "pipeline", "outputs");

const LOCAL_VIDEO_ROOTS: Record<string, string> = {
  "wc2026-swe-eng": process.env.LOCAL_WC2026_VIDEOS || path.join(V2_OUT, "bangkok_swe_eng"),
  "wc2026-foam-women-eng": path.join(V2_OUT, "wc2026_ct1_foam_women_eng"),
  "wc2026-foam-mixed-hkg": path.join(V2_OUT, "wc2026_ct2_foam_mixed_hkg"),
  "wc2026-foam-mixed-ind": path.join(V2_OUT, "wc2026_ct3_foam_mixed_ind"),
  "wc2026-foam-women-ita": path.join(V2_OUT, "wc2026_ct3_foam_women_ita"),
  "wc2026-foam-mixed-jpn": path.join(V2_OUT, "wc2026_ct3_foam_mixed_jpn"),
  "wc2026-foam-men-pur": path.join(V2_OUT, "wc2026_ct3_yt_foam_men_pur"),
  "wc2026-foam-mixed-tpe": path.join(V2_OUT, "wc2026_ct4_yt_tpe"),
  "wc2026-cloth-mixed-fra": path.join(V2_OUT, "wc2026_ct1_cloth_mixed_fra"),
};

/** Serve local rendered MP4s with HTTP 206 byte-range support during dev/preview without bundling them into dist/. */
function localVideoRangePlugin(): Plugin {
  const handleReq = (
    req: import("node:http").IncomingMessage,
    res: import("node:http").ServerResponse,
    next: () => void,
  ) => {
    const url = (req.url || "").split("?")[0];
    if (!url.startsWith("/videos/")) return next();
    const parts = url.slice("/videos/".length).split("/");
    if (parts.length !== 2) return next();
    const [matchId, filename] = parts;
    const root = LOCAL_VIDEO_ROOTS[matchId];
    if (!root || !/^[a-zA-Z0-9._-]+\.mp4$/.test(filename)) return next();

    const filePath = path.join(root, filename);
    if (!fs.existsSync(filePath)) return next();
    const stat = fs.statSync(filePath);
    const total = stat.size;
    const range = req.headers.range;

    if (range) {
      const m = /^bytes=(\d+)-(\d*)$/.exec(range);
      if (!m) {
        res.statusCode = 416;
        res.end();
        return;
      }
      const start = Number(m[1]);
      const end = m[2]
        ? Math.min(Number(m[2]), total - 1)
        : Math.min(start + 4 * 1024 * 1024 - 1, total - 1);
      if (start >= total || end < start) {
        res.statusCode = 416;
        res.setHeader("Content-Range", `bytes */${total}`);
        res.end();
        return;
      }
      res.statusCode = 206;
      res.setHeader("Content-Range", `bytes ${start}-${end}/${total}`);
      res.setHeader("Accept-Ranges", "bytes");
      res.setHeader("Content-Length", String(end - start + 1));
      res.setHeader("Content-Type", "video/mp4");
      if (req.method === "HEAD") {
        res.end();
        return;
      }
      fs.createReadStream(filePath, { start, end }).pipe(res);
      return;
    }

    res.statusCode = 200;
    res.setHeader("Accept-Ranges", "bytes");
    res.setHeader("Content-Length", String(total));
    res.setHeader("Content-Type", "video/mp4");
    if (req.method === "HEAD") {
      res.end();
      return;
    }
    fs.createReadStream(filePath).pipe(res);
  };

  return {
    name: "local-video-range-server",
    configureServer(server) {
      server.middlewares.use(handleReq);
    },
    configurePreviewServer(server) {
      server.middlewares.use(handleReq);
    },
  };
}

export default defineConfig({
  plugins: [react(), localVideoRangePlugin()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8080",
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
