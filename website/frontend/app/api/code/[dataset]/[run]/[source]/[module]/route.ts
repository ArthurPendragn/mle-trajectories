import { NextResponse } from "next/server";
import { cookies } from "next/headers";
import { getPipelineCode } from "@/lib/dal";
import { SESSION_COOKIE, decrypt } from "@/lib/session";

// Fetched by the run page when exactly one pipeline is ticked in the explorer.

export async function GET(_req: Request, ctx: RouteContext<"/api/code/[dataset]/[run]/[source]/[module]">) {
  if (!(await decrypt((await cookies()).get(SESSION_COOKIE)?.value))) {
    return NextResponse.json({ error: "unauthorized" }, { status: 401 });
  }
  const { dataset, run, source, module } = await ctx.params;
  const code = await getPipelineCode(dataset, run, source, module);
  if (!code) return NextResponse.json({ error: "not found" }, { status: 404 });
  return NextResponse.json(code, { headers: { "Cache-Control": "no-store" } });
}
