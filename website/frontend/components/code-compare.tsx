"use client";

import { useEffect, useRef, useState } from "react";
import type { CodePane, PipelineCode } from "@/lib/types";

type State =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; code: PipelineCode };

// the scroll position a pane was just moved to by the other one: its scroll
// event is that move echoing back, not the user
type Echo = { el: HTMLDivElement; top: number; left: number };

function Pane({ pane, bodyRef, onScroll }: {
  pane: CodePane;
  bodyRef: (el: HTMLDivElement | null) => void;
  onScroll: () => void;
}) {
  return (
    <div className="code-pane">
      <div className="code-pane-head">
        <b>{pane.title}</b>
        {pane.file && <span className="mono muted">{pane.file}</span>}
      </div>
      {pane.lines === null
        ? <p className="muted small code-none">No file for this pipeline.</p>
        : (
          <div className="code-body" ref={bodyRef} onScroll={onScroll}>
            {pane.lines.map((line, i) => (
              <div className="code-line" key={i}>
                <span className="ln">{i + 1}</span>
                <span>
                  {line.map(([cat, text], j) =>
                    cat ? <span key={j} className={`tok-${cat}`}>{text}</span> : text)}
                </span>
              </div>
            ))}
          </div>
        )}
    </div>
  );
}

export function CodeCompare({ dataset, run, source, module }: {
  dataset: string;
  run: string;
  source: string;
  module: string;
}) {
  const [state, setState] = useState<State>({ status: "loading" });
  const [sync, setSync] = useState(true);
  const bodies = useRef<(HTMLDivElement | null)[]>([]);
  const echo = useRef<Echo | null>(null);

  const url = `/api/code/${[dataset, run, source, module].map(encodeURIComponent).join("/")}`;

  useEffect(() => {
    const ctrl = new AbortController();
    setState({ status: "loading" });
    (async () => {
      try {
        const res = await fetch(url, { signal: ctrl.signal });
        if (!res.ok) {
          throw new Error(res.status === 404 ? "this source has no file for the pipeline" : `HTTP ${res.status}`);
        }
        const code: PipelineCode = await res.json();
        if (!ctrl.signal.aborted) setState({ status: "ready", code });
      } catch (err) {
        if (!ctrl.signal.aborted) setState({ status: "error", message: (err as Error).message });
      }
    })();
    return () => ctrl.abort();
  }, [url]);

  function scrolled(i: number) {
    const from = bodies.current[i];
    if (!from) return;
    const e = echo.current;
    if (e?.el === from) {
      echo.current = null;
      if (from.scrollTop === e.top && from.scrollLeft === e.left) return;
    }
    const to = bodies.current[1 - i];
    if (!sync || !to) return;
    const range = from.scrollHeight - from.clientHeight;
    const ratio = range > 0 ? from.scrollTop / range : 0;
    const top = to.scrollTop, left = to.scrollLeft;
    to.scrollTop = ratio * (to.scrollHeight - to.clientHeight);
    to.scrollLeft = from.scrollLeft;
    // read back: the browser clamps and rounds, and fires no event when nothing moved
    if (to.scrollTop !== top || to.scrollLeft !== left) {
      echo.current = { el: to, top: to.scrollTop, left: to.scrollLeft };
    }
  }

  if (state.status === "loading") {
    return <p className="muted small"><span className="spinner" /> Loading {module}…</p>;
  }
  if (state.status === "error") {
    return <p className="muted small">Cannot show the code of {module}: {state.message}.</p>;
  }
  const { panes } = state.code;
  return (
    <div className="code-compare">
      <div className="tree-modes">
        <b className="mono">{module}</b>
        {panes.length === 2 && (
          <label>
            <input type="checkbox" checked={sync} onChange={(e) => setSync(e.target.checked)} />
            sync scroll
          </label>
        )}
      </div>
      <div className="code-panes">
        {panes.map((pane, i) => (
          <Pane key={i} pane={pane} bodyRef={(el) => { bodies.current[i] = el; }}
                onScroll={() => scrolled(i)} />
        ))}
      </div>
    </div>
  );
}
