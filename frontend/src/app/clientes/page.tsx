"use client";

import React, { useEffect, useState } from "react";
import { Search } from "lucide-react";
import { apiFetch, ClientDetail, ClientSummary, OFFLINE_CLIENTS } from "@/lib/api";

export default function ClientesPage() {
  const [clients, setClients] = useState<ClientSummary[]>(OFFLINE_CLIENTS);
  const [selectedId, setSelectedId] = useState("DEMO_03_DEJAR_IR");
  const [detail, setDetail] = useState<ClientDetail | null>(null);
  const [search, setSearch] = useState("");

  useEffect(() => {
    apiFetch<ClientSummary[]>("/api/portfolio/clients?limit=50", undefined, OFFLINE_CLIENTS).then((res) => {
      setClients(res.data);
      if (res.data.length > 0 && !res.data.some((c) => c.id_registro === selectedId)) {
        setSelectedId(res.data[0].id_registro);
      }
    });
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    apiFetch<ClientDetail>(`/api/portfolio/clients/${encodeURIComponent(selectedId)}`)
      .then((res) => setDetail(res.data))
      .catch(() => setDetail(null));
  }, [selectedId]);

  const filtered = clients.filter((c) => c.id_registro.toLowerCase().includes(search.toLowerCase()));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Expediente de Cliente — 360° + Flujo Bancario</h1>
        <p className="text-sm text-zinc-400">
          Consulta por <code className="text-[#C084FC]">ID_REGISTRO</code> con derivación Comercial → Créditos/Riesgos → Tribus.
        </p>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
        <div className="card-spotify p-4 space-y-3">
          <div className="flex items-center gap-2 bg-[#121212] border border-zinc-800 rounded-lg px-3 py-2">
            <Search className="w-4 h-4 text-zinc-400" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Buscar ID_REGISTRO..."
              className="bg-transparent text-xs text-white outline-none w-full"
            />
          </div>
          <div className="space-y-1.5 max-h-[460px] overflow-y-auto pr-1">
            {filtered.map((c) => (
              <button
                key={c.id_registro}
                onClick={() => setSelectedId(c.id_registro)}
                className={`w-full text-left p-3 rounded-lg border transition ${
                  selectedId === c.id_registro
                    ? "bg-[#1E1B2E] border-[#A855F7]/60"
                    : "bg-[#121212] border-zinc-800 hover:border-zinc-700"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-semibold text-white">
                  <span>{c.id_registro}</span>
                  <span className="text-[#C084FC]">{(c.prob_target * 100).toFixed(1)} %</span>
                </div>
                <div className="flex items-center justify-between text-[11px] text-zinc-400 mt-1">
                  <span>SBS: {c.sbs_categoria}</span>
                  <span>{c.veredicto}</span>
                </div>
              </button>
            ))}
          </div>
        </div>

        <div className="xl:col-span-2 space-y-4">
          {detail ? (
            <>
              <div className="card-spotify-elevated p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs text-zinc-400">ID_REGISTRO</div>
                    <div className="text-xl font-bold text-white">{detail.id_registro}</div>
                  </div>
                  <span
                    className={`px-3 py-1 rounded-full text-xs font-bold ${
                      detail.veredicto === "Mantener y acelerar"
                        ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                        : detail.veredicto === "Evaluar con cautela en Créditos"
                        ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                        : "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                    }`}
                  >
                    {detail.veredicto}
                  </span>
                </div>
                <p className="text-xs text-zinc-200">{detail.razon_gate}</p>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
                  <div className="bg-[#121212] p-3 rounded-lg">
                    <div className="text-[11px] text-zinc-400">PROB_TARGET</div>
                    <div className="text-lg font-bold text-[#C084FC]">{(detail.prob_target * 100).toFixed(1)} %</div>
                  </div>
                  <div className="bg-[#121212] p-3 rounded-lg">
                    <div className="text-[11px] text-zinc-400">SBS / Atraso</div>
                    <div className="text-lg font-bold text-white">
                      {detail.sbs_categoria} ({detail.peor_atraso_rcc}d)
                    </div>
                  </div>
                  <div className="bg-[#121212] p-3 rounded-lg">
                    <div className="text-[11px] text-zinc-400">SOW / Deuda Comp.</div>
                    <div className="text-lg font-bold text-white">{detail.sow_ent.toFixed(0)} %</div>
                  </div>
                  <div className="bg-[#121212] p-3 rounded-lg">
                    <div className="text-[11px] text-zinc-400">Salud Crediticia</div>
                    <div className="text-lg font-bold text-white">{detail.salud_crediticia_score.toFixed(1)}/100</div>
                  </div>
                </div>
              </div>

              <div className="card-spotify p-5 space-y-3">
                <h2 className="text-sm font-semibold text-white">Enrutamiento: Comercial → Créditos/Riesgos → Tribus</h2>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                  <div className="bg-[#121212] p-3 rounded-lg border border-zinc-800">
                    <div className="text-[#C084FC] font-semibold mb-1">1. Comercial</div>
                    <div className="text-zinc-300">{detail.workflow_routing.comercial}</div>
                  </div>
                  <div className="bg-[#121212] p-3 rounded-lg border border-zinc-800">
                    <div className="text-amber-300 font-semibold mb-1">2. Créditos / Riesgos</div>
                    <div className="text-zinc-300">{detail.workflow_routing.creditos_riesgos}</div>
                  </div>
                  <div className="bg-[#121212] p-3 rounded-lg border border-zinc-800">
                    <div className="text-emerald-300 font-semibold mb-1">3. Tribus de Producto</div>
                    <div className="text-zinc-300">{detail.workflow_routing.tribus_producto}</div>
                  </div>
                </div>
              </div>

              <div className="card-spotify p-5">
                <h2 className="text-sm font-semibold text-white mb-2">Oferta / Acción Comercial</h2>
                {detail.offer.oferta_permitida ? (
                  <div className="text-xs text-emerald-300 space-y-2">
                    <div>
                      Rango de tasa: <strong>{detail.offer.tasa_min} % – {detail.offer.tasa_max} %</strong> · Ticket sugerido:{" "}
                      <strong>S/ {detail.offer.ticket_sugerido?.toLocaleString("es-PE")}</strong>
                    </div>
                    <div className="bg-[#121212] p-3 rounded-lg text-zinc-200 border border-emerald-500/30">
                      {detail.offer.guion_comercial}
                    </div>
                  </div>
                ) : (
                  <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 p-3 rounded-lg">
                    {detail.offer.nota_riesgos}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="card-spotify p-6 text-xs text-zinc-400">
              Selecciona un cliente para ver su expediente completo.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
