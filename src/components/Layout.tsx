import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { BarChart3, Film, HelpCircle, Mic } from "lucide-react";
import { MethodologyDialog } from "./MethodologyDialog";

const NAV_ITEMS = [
  { to: "/", label: "Stats", icon: BarChart3, matchPaths: ["/", "/stats", "/players"] },
  { to: "/film", label: "Film Room", icon: Film, matchPaths: ["/film"] },
  { to: "/annotate", label: "Annotate", icon: Mic, matchPaths: ["/annotate"] },
];

export function Layout() {
  const location = useLocation();
  const [showMethod, setShowMethod] = useState(false);

  return (
    <div className="min-h-dvh flex flex-col bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur-md">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 h-16 flex items-center justify-between gap-3">
          <NavLink to="/" className="flex items-center gap-3 shrink-0 group">
            <div className="h-9 w-9 rounded-lg bg-gradient-to-br from-amber-400 to-yellow-600 text-slate-950 font-extrabold text-sm flex items-center justify-center shadow-lg shadow-amber-500/20">
              DV
            </div>
            <div className="leading-tight">
              <div className="font-bold tracking-tight text-slate-50 text-sm sm:text-base">
                OpenDodgeball Stats
              </div>
              <div className="text-[11px] font-mono text-amber-400/90">
                WC 2026 · DodgeballVision v2.4 (v2 Preview)
              </div>
            </div>
          </NavLink>

          <div className="flex items-center gap-1.5 sm:gap-3">
            <nav aria-label="Primary navigation" className="flex items-center gap-1 overflow-x-auto thin-scroll">
              {NAV_ITEMS.map(({ to, label, icon: Icon, matchPaths }) => {
                const isActive = matchPaths.some((p) =>
                  p === "/" ? location.pathname === "/" : location.pathname.startsWith(p),
                );
                return (
                  <NavLink
                    key={to}
                    to={to}
                    className={[
                      "relative inline-flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium whitespace-nowrap transition-colors",
                      isActive
                        ? "text-amber-300 bg-amber-400/10 after:content-[''] after:absolute after:inset-x-2 after:bottom-0 after:border-b-2 after:border-amber-400"
                        : "text-slate-300 hover:text-white hover:bg-slate-800/70",
                    ].join(" ")}
                  >
                    <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{label}</span>
                  </NavLink>
                );
              })}
            </nav>

            <button
              type="button"
              onClick={() => setShowMethod(true)}
              aria-label="How stats work"
              title="How stats work"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-2 text-xs font-medium text-slate-300 hover:border-amber-400/60 hover:text-amber-200 transition-colors shrink-0"
            >
              <HelpCircle className="h-4 w-4" aria-hidden="true" />
              <span className="hidden md:inline">How Stats Work</span>
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 mx-auto w-full max-w-7xl px-4 sm:px-6 py-6 sm:py-8">
        <Outlet />
      </main>

      <footer className="border-t border-slate-800/80 py-5 text-xs text-slate-500">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 flex flex-wrap items-center justify-between gap-2">
          <span>
            Extracted locally via DodgeballVision v2.4 (YOLO11 + RapidOCR + Qwen3-VL fallback + ByteTrack + WDBF Viterbi).
          </span>
          <span className="font-mono">WDBF World Championship 2026 · Bangkok</span>
        </div>
      </footer>

      <MethodologyDialog open={showMethod} onClose={() => setShowMethod(false)} />
    </div>
  );
}
