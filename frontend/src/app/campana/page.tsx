"use client";

import React, { useEffect, useState } from "react";
import { Download, Play } from "lucide-react";
import { apiFetch, ClientSummary, OFFLINE_CLIENTS } from "@/lib/api";

interface SimResult {
  solo_propension: { llamadas: number; desembolsos_esperados: number; ev_neto_soles: number; desembolsos_riesgosos: number };
  propension_mas_riesgo_sbs: { llamadas: number; desembolsos_esperados: number; ev_neto_soles: number; desembolsos_riesgosos: number };
  calls_saved: number;
  risky_disbursements_avoided: number;
  eligible_clients: ClientSummary[];
}

export default function CampanaPage() {
  const [probMin, setProbMin] = useState(50);
  const [capacity, setCapacity] = useState(120);
  const [sim, setSim] = useState<SimResult | null>(null);

  async function runSim() {
    try {
      const res = await apiFetch<SimResult>("/api/portfolio/campaign/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prob_min: probMin / 100, call_capacity: capacity }),
      });
      setSim(res.data);
    } catch {
      setSim({
        solo_propension: { llamadas: 120, desembolsos_esperados: 78.4, ev_neto_soles: 112000, desembolsos_riesgosos: 21 },
        propension_mas_riesgo_sbs: { llamadas: 99, desembolsos_esperados: 69.2, ev_neto_soles: 138400, desembolsos_riesgosos: 0 },
        calls_saved: 21,
        risky_disbursements_avoided: 21,
        eligible_clients: OFFLINE_CLIENTS.filter((c) => c.pasa_gate),
      });
    }
  }

  useEffect(() => {
    runSim();
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Campaña & Tribus de Producto</h1>
          <p className="text-sm text-zinc-400">
            Comparación <strong className="text-white">Solo propensión</strong> vs.{" "}
            <strong className="text-[#C084FC]">Propensión + Riesgo SBS</strong> y exportación para Comercial.
          </p>
        </div>
        <a
          href={`/api/portfolio/campaign/export?prob_min=${probMin / 100}`}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#8B5CF6] hover:bg-[#A855F7] text-xs font-semibold text-white transition"
        >
          <Download className="w-4 h-4" />
          Exportar CSV filtrado
        </a>
      </div>

      <div className="card-spotify p-5 grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
        <div>
          <label className="text-xs text-zinc-400 block mb-1">Umbral mínimo PROB_TARGET ({probMin} %)</label>
          <input
            type="range"
            min={20}
            max={90}
            step={5}
            value={probMin}
            onChange={(e) => setProbMin(Number(e.target.value))}
            className="w-full accent-[#8B5CF6]"
          />
        </div>
        <div>
          <label className="text-xs text-zinc-400 block mb-1">Capacidad de llamadas ({capacity})</label>
          <input
            type="range"
            min={20}
            max={300}
            step={10}
            value={capacity}
            onChange={(e) => setCapacity(Number(e.target.value))}
            className="w-full accent-[#8B5CF6]"
          />
        </div>
        <button
          onClick={runSim}
          className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-[#8B5CF6] hover:bg-[#A855F7] text-xs font-semibold text-white transition"
        >
          <Play className="w-4 h-4" />
          Simular campaña
        </button>
      </div>

      {sim && (
        <>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="card-spotify p-4">
              <div className="text-xs text-zinc-400">Llamadas ahorradas</div>
              <div className="text-2xl font-bold text-[#C084FC] mt-1">{sim.calls_saved}</div>
            </div>
            <div className="card-spotify p-4">
              <div className="text-xs text-zinc-400">Desembolsos riesgosos evitados</div>
              <div className="text-2xl font-bold text-emerald-400 mt-1">{sim.risky_disbursements_avoided}</div>
            </div>
            <div className="card-spotify p-4">
              <div className="text-xs text-zinc-400">EV Neto con Gate SBS</div>
              <div className="text-2xl font-bold text-white mt-1">
                S/ {sim.propension_mas_riesgo_sbs.ev_neto_soles.toLocaleString("es-PE")}
              </div>
            </div>
          </div>

          <div className="card-spotify p-5 overflow-x-auto">
            <h2 className="text-sm font-semibold text-white mb-3">Comparativa de estrategias</h2>
            <table className="w-full text-xs text-left">
              <thead className="text-zinc-400 border-b border-zinc-800">
                <tr>
                  <th className="py-2">Estrategia</th>
                  <th className="py-2">Llamadas</th>
                  <th className="py-2">Desembolsos esp.</th>
                  <th className="py-2">EV Neto (S/)</th>
                  <th className="py-2">Desembolsos riesgosos</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                <tr>
                  <td className="py-2.5 text-zinc-300">Solo propensión (sin filtro SBS)</td>
                  <td>{sim.solo_propension.llamadas}</td>
                  <td>{sim.solo_propension.desembolsos_esperados}</td>
                  <td>S/ {sim.solo_propension.ev_neto_soles.toLocaleString("es-PE")}</td>
                  <td className="text-rose-400 font-semibold">{sim.solo_propension.desembolsos_riesgosos}</td>
                </tr>
                <tr className="bg-[#1E1B2E]/50">
                  <td className="py-2.5 text-[#C084FC] font-semibold">Propensión + Riesgo SBS (CRED)</td>
                  <td>{sim.propension_mas_riesgo_sbs.llamadas}</td>
                  <td>{sim.propension_mas_riesgo_sbs.desembolsos_esperados}</td>
                  <td>S/ {sim.propension_mas_riesgo_sbs.ev_neto_soles.toLocaleString("es-PE")}</td>
                  <td className="text-emerald-400 font-semibold">0</td>
                </tr>
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
