import path from "node:path";

const DIST_DIR = path.resolve("./dist");
const INDEX_FILE = path.join(DIST_DIR, "index.html");
const PORT = Number(process.env.PORT ?? 3000);

Bun.serve({
  port: PORT,
  async fetch(req) {
    let pathname: string;
    try {
      pathname = decodeURIComponent(new URL(req.url).pathname);
    } catch {
      return new Response("Bad Request", { status: 400 });
    }

    const relative = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    const filePath = path.resolve(DIST_DIR, relative);

    if (filePath.startsWith(`${DIST_DIR}${path.sep}`)) {
      const file = Bun.file(filePath);
      if (await file.exists()) {
        return new Response(file);
      }
    }

    if (pathname.startsWith("/assets/")) {
      return new Response("Not Found", { status: 404 });
    }

    return new Response(Bun.file(INDEX_FILE));
  },
});

console.log(`ResearchLoop frontend listening on http://0.0.0.0:${PORT}`);
