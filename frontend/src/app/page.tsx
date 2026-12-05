"use client";

import React, { useEffect, useState } from "react";
import { ArrowRightLeft, Flame, ShieldCheck, TrendingUp, Users } from "lucide-react";
import { apiFetch, OFFLINE_OVERVIEW, PortfolioOverview } from "@/lib/api";

export default function OverviewPage() {
  const [overview, setOverview] = useState<PortfolioOverview>(OFFLINE_OVERVIEW);
  const [isOffline, setIsOffline] = useState(false);
  const [swapping, setSwapping] = useState(false);

  async function loadOverview() {
    const res = await apiFetch<PortfolioOverview>("/api/portfolio/overview", undefined, OFFLINE_OVERVIEW);
    setOverview(res.data);
    setIsOffline(res.isOffline);
  }

  useEffect(() => {
    loadOverview();
  }, []);

  async function handleQuickSwap() {
    setSwapping(true);
    const nextMode = overview.model_status.active_mode === "baseline_mvp" ? "cred_152" : "baseline_mvp";
    try {
      await apiFetch("/api/model/swap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_mode: nextMode }),
      });
      await loadOverview();
    } catch {
      // ignore in offline mode
    } finally {
      setSwapping(false);
    }
  }

  const verdictOrder = [
    "Mantener y acelerar",
    "Evaluar con cautela en Créditos",
    "Dejar ir / No priorizar",
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Pulso de Cartera — CRED</h1>
          <p className="text-sm text-zinc-400">
            Propensión de desembolso (<code className="text-[#C084FC]">TARGET=1</code>), riesgo de fuga a competencia y filtro SBS.
          </p>
        </div>

        <div className="card-spotify-elevated px-4 py-2.5 flex items-center gap-3">
          <div>
            <div className="text-[11px] text-zinc-400">Modelo activo</div>
            <div className="text-xs font-semibold text-[#C084FC]">
              {overview.model_status.active_mode === "baseline_mvp"
                ? "Provisional: modelo_mvp_baseline.joblib (47 vars)"
                : "Motor Final: CRED 152 variables"}
            </div>
          </div>
          <button
            onClick={handleQuickSwap}
            disabled={swapping || isOffline}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#8B5CF6] hover:bg-[#A855F7] text-xs font-medium text-white transition disabled:opacity-50"
          >
            <ArrowRightLeft className="w-3.5 h-3.5" />
            Swap
          </button>
        </div>
      </div>

      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="card-spotify p-5">
          <div className="flex items-center justify-between text-zinc-400 text-xs mb-2">
            <span>% Clientes con prob. TARGET (Alta/Media)</span>
            <TrendingUp className="w-4 h-4 text-[#A855F7]" />
          </div>
          <div className="text-3xl font-bold text-white">{overview.pct_target_alto_medio} %</div>
          <div className="text-xs text-zinc-400 mt-1">
            Alta: <span className="text-[#C084FC] font-semibold">{overview.pct_target_alto} %</span> · Promedio:{" "}
            {overview.avg_prob_target} %
          </div>
        </div>

        <div className="card-spotify p-5">
          <div className="flex items-center justify-between text-zinc-400 text-xs mb-2">
            <span>% Riesgo de fuga a competencia</span>
            <Flame className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-3xl font-bold text-amber-300">{overview.pct_riesgo_fuga_competencia} %</div>
          <div className="text-xs text-zinc-400 mt-1">
            Fuga costosa: <span className="text-amber-300 font-semibold">{overview.fuga_costosa_count}</span> · Conveniente:{" "}
            <span className="text-emerald-400 font-semibold">{overview.fuga_conveniente_count}</span>
          </div>
        </div>

        <div className="card-spotify p-5">
          <div className="flex items-center justify-between text-zinc-400 text-xs mb-2">
            <span>EV Esperado (con Risk Gate SBS)</span>
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-3xl font-bold text-emerald-400">
            S/ {overview.ev_total_filtrado.toLocaleString("es-PE")}
          </div>
          <div className="text-xs text-zinc-400 mt-1">
            Sin filtro SBS: S/ {overview.ev_total_sin_filtro.toLocaleString("es-PE")}
          </div>
        </div>

        <div className="card-spotify p-5">
          <div className="flex items-center justify-between text-zinc-400 text-xs mb-2">
            <span>Total Clientes Evaluados</span>
            <Users className="w-4 h-4 text-[#C084FC]" />
          </div>
          <div className="text-3xl font-bold text-white">{overview.total_clients.toLocaleString("es-PE")}</div>
          <div className="text-xs text-zinc-400 mt-1">
            Prioridad Alta: {overview.priority_distribution["Alta"] ?? 0} · Media: {overview.priority_distribution["Media"] ?? 0}
          </div>
        </div>
      </div>

      {/* Distributions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="card-spotify p-5">
          <h2 className="text-sm font-semibold text-white mb-4">Veredictos del Risk Gate SBS</h2>
          <div className="space-y-3">
            {verdictOrder.map((v) => {
              const count = overview.verdict_distribution[v] ?? 0;
              const pct = overview.total_clients ? Math.round((100 * count) / overview.total_clients) : 0;
              const barColor =
                v === "Mantener y acelerar"
                  ? "bg-emerald-500"
                  : v === "Evaluar con cautela en Créditos"
                  ? "bg-amber-500"
                  : "bg-rose-500";
              return (
                <div key={v}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-zinc-200">{v}</span>
                    <span className="text-zinc-400">
                      {count} ({pct} %)
                    </span>
                  </div>
                  <div className="w-full h-2.5 bg-zinc-900 rounded-full overflow-hidden">
                    <div className={`h-full ${barColor}`} style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card-spotify p-5">
          <h2 className="text-sm font-semibold text-white mb-4">Distribución SBS (Últimos 12 meses)</h2>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
            {Object.entries(overview.sbs_distribution).map(([cat, count]) => (
              <div key={cat} className="bg-[#121212] border border-zinc-800 rounded-lg p-3">
                <div className="text-[11px] text-zinc-400">{cat}</div>
                <div className="text-xl font-bold text-white mt-0.5">{count}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
