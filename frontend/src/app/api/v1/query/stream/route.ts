import { NextRequest } from "next/server";

const BACKEND =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

/**
 * Streaming SSE proxy for /api/v1/query/stream.
 *
 * Unlike the buffering query proxy, this route pipes the upstream
 * ReadableStream directly to the client without ever calling .text() or
 * .json() — doing so would buffer the entire body and defeat streaming.
 *
 * The connection timeout only covers the initial fetch(); once the upstream
 * connection is established we clear it and let the stream flow until the
 * backend sends [DONE].
 */
export const dynamic = "force-dynamic";

export async function POST(req: NextRequest) {
  const body = await req.text();

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30_000); // 30 s to connect

  try {
    const upstream = await fetch(`${BACKEND}/api/v1/query/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      signal: controller.signal,
    });

    clearTimeout(timer); // connected — stream flows on its own schedule

    if (!upstream.ok || !upstream.body) {
      const text = await upstream.text();
      return new Response(text, { status: upstream.status });
    }

    return new Response(upstream.body, {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
      },
    });
  } catch (err: unknown) {
    clearTimeout(timer);
    const message = err instanceof Error ? err.message : "Backend unreachable";
    console.error("[query/stream proxy]", message);
    return Response.json(
      { detail: `Stream proxy error: ${message}` },
      { status: 502 }
    );
  }
}
