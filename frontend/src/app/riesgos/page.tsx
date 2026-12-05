"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function RiesgosPage() {
  const [gov, setGov] = useState<any>(null);
  const [drift, setDrift] = useState<any>(null);

  useEffect(() => {
    apiFetch("/api/governance/risk-gate").then((r) => setGov(r.data)).catch(() => {});
    apiFetch("/api/governance/drift").then((r) => setDrift(r.data)).catch(() => {});
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Riesgos, Drift & Gobernanza</h1>
        <p className="text-sm text-zinc-400">
          Auditoría del Risk Gate SBS, equidad (sin <code className="text-[#C084FC]">GENERO</code>/<code className="text-[#C084FC]">EDAD</code> en reglas), PSI drift y Ley N.° 29733.
        </p>
      </div>

      {gov && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="card-spotify p-5 space-y-2">
            <h2 className="text-sm font-semibold text-white">Sanity Checks & Cumplimiento</h2>
            <div className="text-xs text-zinc-300">
              Correlación Spearman (Score Salud Crediticia vs. Atraso):{" "}
              <strong className="text-[#C084FC]">{gov.spearman_score_vs_atraso}</strong>
            </div>
            <div className="text-xs text-zinc-400">{gov.ley_29733}</div>
          </div>

          <div className="card-spotify p-5">
            <h2 className="text-sm font-semibold text-white mb-2">Equidad por Género (% por veredicto)</h2>
            <pre className="text-[11px] text-zinc-300 overflow-x-auto bg-[#121212] p-3 rounded-lg">
              {JSON.stringify(gov.fairness_genero, null, 2)}
            </pre>
          </div>
        </div>
      )}

      {drift && (
        <div className="card-spotify p-5">
          <h2 className="text-sm font-semibold text-white mb-3">Monitor de Drift (PSI) — Estado: {drift.status}</h2>
          <table className="w-full text-xs text-left">
            <thead className="text-zinc-400 border-b border-zinc-800">
              <tr>
                <th className="py-2">Variable</th>
                <th className="py-2">PSI</th>
                <th className="py-2">Estado</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70">
              {drift.features?.map((f: any) => (
                <tr key={f.variable}>
                  <td className="py-2 text-white">{f.variable}</td>
                  <td className="py-2 text-[#C084FC]">{f.psi}</td>
                  <td className="py-2 text-emerald-400">{f.estado}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
