"use client";

import React, { useEffect, useState } from "react";
import { ArrowRightLeft, Upload } from "lucide-react";
import { apiFetch, ModelStatus } from "@/lib/api";

export default function ModeloPage() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [batchResult, setBatchResult] = useState<{ total_rows: number; predictions: any[] } | null>(null);
  const [loadingSwap, setLoadingSwap] = useState(false);

  async function loadStatus() {
    try {
      const res = await apiFetch<ModelStatus>("/api/model/status");
      setStatus(res.data);
    } catch {
      // ignore offline
    }
  }

  useEffect(() => {
    loadStatus();
  }, []);

  async function swapTo(mode: "baseline_mvp" | "cred_152") {
    setLoadingSwap(true);
    try {
      const res = await apiFetch<ModelStatus>("/api/model/swap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_mode: mode }),
      });
      setStatus(res.data);
    } finally {
      setLoadingSwap(false);
    }
  }

  async function handleCsvUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/scoring/batch-csv", { method: "POST", body: form });
    if (res.ok) {
      setBatchResult(await res.json());
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Modelo & Intercambio CRED (Hot-Swap)</h1>
        <p className="text-sm text-zinc-400">
          Intercambio sin downtime entre el modelo provisional (47 variables) y el motor final CRED (152 variables).
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className={`card-spotify p-5 ${status?.active_mode === "baseline_mvp" ? "border-[#A855F7]" : ""}`}>
          <div className="text-xs text-zinc-400">Modelo Provisional</div>
          <div className="text-lg font-bold text-white mt-1">baseline_mvp (47 predictores)</div>
          <p className="text-xs text-zinc-400 mt-1">
            RandomForestClassifier (`modelo_mvp_baseline.joblib`) con normalización automática de columnas.
          </p>
          <button
            onClick={() => swapTo("baseline_mvp")}
            disabled={loadingSwap}
            className="mt-4 inline-flex items-center gap-2 px-3 py-2 rounded-lg bg-zinc-800 hover:bg-[#8B5CF6] text-xs font-semibold text-white transition"
          >
            <ArrowRightLeft className="w-3.5 h-3.5" />
            Activar baseline_mvp
          </button>
        </div>

        <div className={`card-spotify p-5 ${status?.active_mode === "cred_152" ? "border-[#A855F7]" : ""}`}>
          <div className="text-xs text-[#C084FC]">Motor Final Producción</div>
          <div className="text-lg font-bold text-white mt-1">cred_152 (152 variables)</div>
          <p className="text-xs text-zinc-400 mt-1">
            47 base + 54 dominio bancario + 43 panel temporal 1M multipase + 8 peer-group.
          </p>
          <button
            onClick={() => swapTo("cred_152")}
            disabled={loadingSwap}
            className="mt-4 inline-flex items-center gap-2 px-3 py-2 rounded-lg bg-[#8B5CF6] hover:bg-[#A855F7] text-xs font-semibold text-white transition"
          >
            <ArrowRightLeft className="w-3.5 h-3.5" />
            Activar cred_152
          </button>
        </div>
      </div>

      <div className="card-spotify p-5 space-y-3">
        <h2 className="text-sm font-semibold text-white">Scoring Batch por CSV (con Risk Gate SBS integrado)</h2>
        <label className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#1E1B2E] border border-[#A855F7]/40 hover:border-[#A855F7] text-xs font-medium text-[#C084FC] cursor-pointer">
          <Upload className="w-4 h-4" />
          Subir CSV (ej. sample_input.csv)
          <input type="file" accept=".csv" onChange={handleCsvUpload} className="hidden" />
        </label>

        {batchResult && (
          <div className="overflow-x-auto pt-2">
            <div className="text-xs text-zinc-400 mb-2">Filas procesadas: {batchResult.total_rows}</div>
            <table className="w-full text-xs text-left">
              <thead className="text-zinc-400 border-b border-zinc-800">
                <tr>
                  <th className="py-2">ID_REGISTRO</th>
                  <th className="py-2">PROB_TARGET</th>
                  <th className="py-2">SBS</th>
                  <th className="py-2">Veredicto Risk Gate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                {batchResult.predictions.slice(0, 10).map((r) => (
                  <tr key={r.id_registro}>
                    <td className="py-2 text-white">{r.id_registro}</td>
                    <td className="py-2 text-[#C084FC]">{(r.prob_target * 100).toFixed(1)} %</td>
                    <td className="py-2">{r.sbs_categoria}</td>
                    <td className="py-2">{r.veredicto}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
