"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  Bot,
  Cpu,
  LayoutDashboard,
  Send,
  ShieldAlert,
  Sparkles,
  Target,
  UserCheck,
  WifiOff,
} from "lucide-react";
import { apiFetch, ModelStatus } from "@/lib/api";

interface ChatMsg {
  role: "user" | "assistant";
  text: string;
  meta?: string;
}

const NAV_ITEMS = [
  { href: "/", label: "Pulso de Cartera", icon: LayoutDashboard },
  { href: "/campana", label: "Campaña & Tribus", icon: Target },
  { href: "/clientes", label: "Expediente Cliente", icon: UserCheck },
  { href: "/modelo", label: "Modelo & Swap CRED", icon: Cpu },
  { href: "/riesgos", label: "Riesgos & Gobernanza", icon: ShieldAlert },
];

const QUICK_PROMPTS = [
  "¿Conviene retener a este cliente?",
  "¿Qué dice su calificación SBS y atraso?",
  "¿Cuál es su riesgo de fuga a la competencia?",
  "¿Cuántos clientes del top no conviene retener?",
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [warmingUp, setWarmingUp] = useState(true);
  const [isOffline, setIsOffline] = useState(false);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);

  const [clientId, setClientId] = useState("DEMO_03_DEJAR_IR");
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      role: "assistant",
      text: "Soy el Analista Virtual CRED. Evalúo probabilidad TARGET junto con riesgo SBS antes de enviar clientes a Comercial.",
      meta: "Listo · Modo trazable",
    },
  ]);

  useEffect(() => {
    let active = true;
    async function checkHealth() {
      try {
        const res = await apiFetch<{ warmed_up: boolean; model_status: ModelStatus }>("/api/health");
        if (!active) return;
        setModelStatus(res.data.model_status);
        setWarmingUp(!res.data.warmed_up);
        setIsOffline(false);
      } catch {
        if (!active) return;
        setIsOffline(true);
        setWarmingUp(false);
      }
    }
    checkHealth();
    const timer = setInterval(checkHealth, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  async function sendQuestion(q: string) {
    if (!q.trim() || sending) return;
    const question = q.trim();
    setMessages((prev) => [...prev, { role: "user", text: question }]);
    setInput("");
    setSending(true);

    try {
      const res = await apiFetch<{
        intent: string;
        tools_called: string[];
        veredicto?: string;
        answer: string;
        disclaimer: string;
      }>("/api/agent/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, id_registro: clientId || null }),
      });

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `${res.data.answer}\n\n_${res.data.disclaimer}_`,
          meta: `Intent: ${res.data.intent} · Tools: ${res.data.tools_called.join(", ") || "resumen"}`,
        },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text:
            "Modo respaldo offline: recuerda que alta propensión TARGET con SBS Deficiente/Dudoso/Pérdida siempre recibe veredicto **Dejar ir / No priorizar**.",
          meta: "Fallback offline",
        },
      ]);
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#09090B] text-zinc-100 flex flex-col lg:flex-row">
      {/* Left Spotify-style Sidebar */}
      <aside className="w-full lg:w-64 bg-[#121212] border-b lg:border-b-0 lg:border-r border-zinc-800 p-4 flex flex-col justify-between shrink-0">
        <div>
          <div className="flex items-center gap-2.5 px-2 py-2 mb-6">
            <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-[#8B5CF6] to-[#A855F7] flex items-center justify-center shadow-lg shadow-violet-500/20">
              <Sparkles className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="font-bold text-base tracking-tight text-white">CRED · Datateros</div>
              <div className="text-[11px] text-violet-300/80">Data League 2026 · FIEECS-UNI</div>
            </div>
          </div>

          <nav className="space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition ${
                    active
                      ? "bg-[#8B5CF6]/20 text-[#C084FC] border border-[#A855F7]/40"
                      : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-900"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {item.label}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="mt-6 pt-4 border-t border-zinc-800 space-y-2 text-xs">
          <div className="text-zinc-400 font-medium">Flujo Banca Empresa</div>
          <div className="text-[11px] text-zinc-300 bg-[#18181B] p-2.5 rounded-lg border border-zinc-800 leading-relaxed">
            <span className="text-[#C084FC] font-semibold">Comercial</span> →{" "}
            <span className="text-amber-300 font-semibold">Créditos/Riesgos</span> →{" "}
            <span className="text-emerald-300 font-semibold">Tribus Producto</span>
          </div>
          {warmingUp && (
            <div className="flex items-center gap-2 text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg px-2.5 py-2">
              <Activity className="w-3.5 h-3.5 animate-pulse" />
              <span>Despertando motor ML...</span>
            </div>
          )}
          {isOffline && (
            <div className="flex items-center gap-2 text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg px-2.5 py-2">
              <WifiOff className="w-3.5 h-3.5" />
              <span>Respaldo offline activo</span>
            </div>
          )}
          {modelStatus && !isOffline && (
            <div className="text-[11px] text-zinc-400 px-1">
              Motor: <span className="text-[#C084FC] font-semibold">{modelStatus.active_mode}</span> ({modelStatus.features_count} vars)
            </div>
          )}
        </div>
      </aside>

      {/* Center Main Content */}
      <main className="flex-1 p-5 lg:p-7 overflow-y-auto">{children}</main>

      {/* Persistent Right Panel: Analista Virtual */}
      <aside className="w-full lg:w-96 bg-[#121212] border-t lg:border-t-0 lg:border-l border-zinc-800 p-4 flex flex-col shrink-0">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <div className="w-7 h-7 rounded-md bg-[#8B5CF6]/20 border border-[#A855F7]/40 flex items-center justify-center">
              <Bot className="w-4 h-4 text-[#C084FC]" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white">Analista Virtual</h2>
              <p className="text-[11px] text-zinc-400">Regla SBS + Propensión TARGET</p>
            </div>
          </div>
          <span className="text-[10px] px-2 py-0.5 rounded-full bg-[#8B5CF6]/20 text-[#C084FC] border border-[#A855F7]/30">
            Grounded
          </span>
        </div>

        <div className="mb-3">
          <label className="text-[11px] text-zinc-400 block mb-1">Cliente activo (ID_REGISTRO)</label>
          <input
            value={clientId}
            onChange={(e) => setClientId(e.target.value)}
            placeholder="Ej. DEMO_03_DEJAR_IR o DL1000258"
            className="w-full bg-[#18181B] border border-zinc-700 focus:border-[#A855F7] rounded-lg px-3 py-1.5 text-xs text-white outline-none"
          />
        </div>

        <div className="flex flex-wrap gap-1.5 mb-3">
          {QUICK_PROMPTS.map((qp) => (
            <button
              key={qp}
              onClick={() => sendQuestion(qp)}
              className="text-[11px] text-left px-2.5 py-1 rounded-md bg-[#18181B] hover:bg-[#1E1B2E] border border-zinc-800 hover:border-[#A855F7]/50 text-zinc-300 transition"
            >
              {qp}
            </button>
          ))}
        </div>

        <div className="flex-1 min-h-[240px] max-h-[420px] lg:max-h-none overflow-y-auto space-y-2.5 pr-1 mb-3">
          {messages.map((m, idx) => (
            <div
              key={idx}
              className={`p-3 rounded-lg text-xs leading-relaxed ${
                m.role === "user"
                  ? "bg-[#8B5CF6]/20 border border-[#A855F7]/30 text-white ml-6"
                  : "bg-[#18181B] border border-zinc-800 text-zinc-200 mr-2"
              }`}
            >
              <div className="whitespace-pre-wrap">{m.text}</div>
              {m.meta && <div className="text-[10px] text-zinc-500 mt-1.5">{m.meta}</div>}
            </div>
          ))}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendQuestion(input);
          }}
          className="flex gap-2"
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Pregunta sobre riesgo, SBS o fuga..."
            className="flex-1 bg-[#18181B] border border-zinc-700 focus:border-[#A855F7] rounded-lg px-3 py-2 text-xs text-white outline-none"
          />
          <button
            type="submit"
            disabled={sending}
            className="px-3 py-2 rounded-lg bg-[#8B5CF6] hover:bg-[#A855F7] text-white transition disabled:opacity-50"
          >
            <Send className="w-4 h-4" />
          </button>
        </form>
      </aside>
    </div>
  );
}
