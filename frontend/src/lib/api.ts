export interface ModelStatus {
  active_mode: string;
  features_count: number;
  version: string;
  weights: Record<string, number>;
  warmed_up: boolean;
  prod_model_available: boolean;
  description: string;
}

export interface PortfolioOverview {
  total_clients: number;
  pct_target_alto_medio: number;
  pct_target_alto: number;
  avg_prob_target: number;
  priority_distribution: Record<string, number>;
  pct_riesgo_fuga_competencia: number;
  fuga_costosa_count: number;
  fuga_conveniente_count: number;
  verdict_distribution: Record<string, number>;
  sbs_distribution: Record<string, number>;
  ev_total_filtrado: number;
  ev_total_sin_filtro: number;
  model_status: ModelStatus;
}

export interface ClientSummary {
  id_registro: string;
  fecha: string;
  prob_target: number;
  prioridad: string;
  decile: number;
  sbs_categoria: string;
  peor_atraso_rcc: number;
  apalancamiento_rcc: number;
  sow_ent: number;
  deuda_competencia: number;
  fuga_comp_1m: number;
  riesgo_fuga_score: number;
  veredicto: string;
  razon_gate: string;
  area_destino: string;
  tribu_producto: string;
  pasa_gate: boolean;
  salud_crediticia_score: number;
  ev_esperado: number;
  data_source: string;
}

export interface ClientDetail extends ClientSummary {
  peor_calificacion_rcc_ult12m: string | null;
  uso_tc_vs_ingreso: number;
  salcap_tot_rcc: number;
  saldo_vigente: number;
  ingreso: number;
  tasa_min_ent: number;
  tasa_max_ent: number;
  tasa_maxima_actual_ent: number;
  ticket_promedio: number;
  antiguedad_sf: number;
  pg_rat_tasa_max_grp: number;
  score_etiqueta: string;
  shap_top5: { feature: string; shap: number }[];
  workflow_routing: {
    comercial: string;
    creditos_riesgos: string;
    tribus_producto: string;
  };
  offer: {
    oferta_permitida: boolean;
    tasa_min?: number;
    tasa_max?: number;
    ticket_sugerido?: number;
    guion_comercial?: string;
    nota_riesgos?: string;
  };
  model_mode: string;
}

export const OFFLINE_OVERVIEW: PortfolioOverview = {
  total_clients: 245,
  pct_target_alto_medio: 64.5,
  pct_target_alto: 28.2,
  avg_prob_target: 51.4,
  priority_distribution: { Alta: 69, Media: 89, Baja: 87 },
  pct_riesgo_fuga_competencia: 34.7,
  fuga_costosa_count: 52,
  fuga_conveniente_count: 33,
  verdict_distribution: {
    "Mantener y acelerar": 112,
    "Evaluar con cautela en Créditos": 94,
    "Dejar ir / No priorizar": 39,
  },
  sbs_distribution: {
    Normal: 168,
    CPP: 38,
    Deficiente: 21,
    Dudoso: 10,
    Pérdida: 5,
    "Sin información": 3,
  },
  ev_total_filtrado: 482300,
  ev_total_sin_filtro: 391500,
  model_status: {
    active_mode: "baseline_mvp",
    features_count: 47,
    version: "modelo_mvp_baseline_v2 (respaldo offline)",
    weights: { RandomForestClassifier: 1.0 },
    warmed_up: false,
    prod_model_available: false,
    description: "Modo respaldo offline activo mientras despierta el backend.",
  },
};

export const OFFLINE_CLIENTS: ClientSummary[] = [
  {
    id_registro: "DEMO_01_MANTENER",
    fecha: "2025-09-30",
    prob_target: 0.87,
    prioridad: "Alta",
    decile: 10,
    sbs_categoria: "Normal",
    peor_atraso_rcc: 0,
    apalancamiento_rcc: 4.2,
    sow_ent: 38.0,
    deuda_competencia: 12400,
    fuga_comp_1m: 1,
    riesgo_fuga_score: 0.62,
    veredicto: "Mantener y acelerar",
    razon_gate: "Propensión de 87 %, SBS Normal y 0 días de atraso: cliente sano para retención prioritaria.",
    area_destino: "Comercial → Tribus de Producto",
    tribu_producto: "Tribu Retención & Compra de Deuda",
    pasa_gate: true,
    salud_crediticia_score: 84.5,
    ev_esperado: 2450,
    data_source: "offline_fallback",
  },
  {
    id_registro: "DEMO_02_CAUTELA",
    fecha: "2025-09-30",
    prob_target: 0.81,
    prioridad: "Alta",
    decile: 9,
    sbs_categoria: "CPP",
    peor_atraso_rcc: 18,
    apalancamiento_rcc: 9.5,
    sow_ent: 52.0,
    deuda_competencia: 8900,
    fuga_comp_1m: 0,
    riesgo_fuga_score: 0.41,
    veredicto: "Evaluar con cautela en Créditos",
    razon_gate: "Propensión de 81 % con SBS CPP y 18 días de atraso: pre-evaluar en Créditos.",
    area_destino: "Créditos / Riesgos → Comercial",
    tribu_producto: "Tribu Préstamos Personales & Convenios",
    pasa_gate: true,
    salud_crediticia_score: 58.2,
    ev_esperado: 1120,
    data_source: "offline_fallback",
  },
  {
    id_registro: "DEMO_03_DEJAR_IR",
    fecha: "2025-09-30",
    prob_target: 0.92,
    prioridad: "Alta",
    decile: 10,
    sbs_categoria: "Deficiente",
    peor_atraso_rcc: 48,
    apalancamiento_rcc: 14.8,
    sow_ent: 30.0,
    deuda_competencia: 34000,
    fuga_comp_1m: 1,
    riesgo_fuga_score: 0.74,
    veredicto: "Dejar ir / No priorizar",
    razon_gate: "Aunque tiene 92 % de probabilidad de pedir crédito, presenta calificación SBS Deficiente: no conviene competir.",
    area_destino: "Riesgos / Recuperaciones",
    tribu_producto: "Tribu Retención & Compra de Deuda",
    pasa_gate: false,
    salud_crediticia_score: 28.0,
    ev_esperado: -1850,
    data_source: "offline_fallback",
  },
];

export async function apiFetch<T>(
  path: string,
  options?: RequestInit,
  fallback?: T
): Promise<{ data: T; isOffline: boolean }> {
  try {
    const res = await fetch(path, {
      ...options,
      cache: "no-store",
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = (await res.json()) as T;
    return { data, isOffline: false };
  } catch {
    if (fallback !== undefined) {
      return { data: fallback, isOffline: true };
    }
    throw new Error("Backend no disponible");
  }
}
