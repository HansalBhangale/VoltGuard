import type { Counterfactual4QChartPayload, PQTraceRecord } from "../types";
import type { ColdStartForecastResponse } from "../types";
const C = {
  ink: "#14181d",
  mute: "#5d6672",
  line: "#e1e4e8",
  load: "#a7aeb8",
  grid: "#1f5fae",
  risk: "#c98a06",
  peak: "#d9480f",
  charge: "#0e8476",
};

const FONT = "Archivo, system-ui, sans-serif";

const reducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const narrow = () => typeof window !== "undefined" && window.innerWidth < 640;

const tooltipBase = {
  backgroundColor: C.ink,
  borderWidth: 0,
  padding: [10, 14],
  textStyle: { color: "#fff", fontSize: 12, fontFamily: FONT },
};

const axisText = { color: C.mute, fontSize: 11, fontFamily: FONT };

const legendBase = {
  top: 0,
  left: 0,
  icon: "roundRect",
  itemWidth: 12,
  itemHeight: 4,
  itemGap: 16,
  textStyle: axisText,
};

const f1 = (n: number) => Number(n.toFixed(1));
const f3 = (n: number) => Number(n.toFixed(3));

/**
 * Signature visual: 4-Quadrant Inverter P-Q Capability Circle (P^2 + Q^2 <= S_max^2).
 */
export function buildPQCapabilityChart(points: [number, number][], sMaxKva: number) {
  const r = Math.max(50, sMaxKva);
  const bound = Math.ceil((r * 1.16) / 10) * 10;

  // Closed reference circle P^2 + Q^2 = S_max^2
  const circleCoords: [number, number][] = [];
  for (let deg = 0; deg <= 360; deg += 4) {
    const rad = (deg * Math.PI) / 180;
    circleCoords.push([f1(r * Math.cos(rad)), f1(r * Math.sin(rad))]);
  }

  const nominalPts: [number, number][] = [];
  const boundaryPts: [number, number][] = [];
  for (const [p, q] of points) {
    const mag = Math.hypot(p, q);
    if (mag >= r * 0.96) {
      boundaryPts.push([p, q]);
    } else {
      nominalPts.push([p, q]);
    }
  }

  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: FONT },
    animationDuration: reducedMotion() ? 0 : 750,
    animationEasing: "cubicOut" as const,
    tooltip: {
      trigger: "item",
      ...tooltipBase,
      formatter: (params: { seriesName: string; value: [number, number] }) => {
        if (params.seriesName === "Inverter limit") {
          return `Inverter rating boundary: ${r.toFixed(0)} kVA`;
        }
        const [p, q] = params.value;
        const s = Math.hypot(p, q);
        const mode = p < -0.5 ? "Discharging" : p > 0.5 ? "Charging" : "Reactive only";
        return (
          `<b>${mode}</b><br/>Active P: ${p.toFixed(1)} kW<br/>` +
          `Reactive Q: ${q.toFixed(1)} kVAr<br/>Apparent S: ${s.toFixed(1)} / ${r.toFixed(0)} kVA`
        );
      },
    },
    legend: {
      ...legendBase,
      data: ["Inverter limit", "Operating points", "Near limit (>=96%)"],
    },
    grid: { left: 54, right: 20, top: narrow() ? 70 : 48, bottom: 48 },
    xAxis: {
      type: "value",
      name: "Active P (kW): − discharge / + charge",
      nameLocation: "middle",
      nameGap: 30,
      min: -bound,
      max: bound,
      nameTextStyle: axisText,
      axisLabel: axisText,
      axisLine: { onZero: true, lineStyle: { color: "#b6bec8", width: 1 } },
      splitLine: { lineStyle: { color: C.line } },
    },
    yAxis: {
      type: "value",
      name: "Reactive Q (kVAr)",
      min: -bound,
      max: bound,
      nameTextStyle: axisText,
      axisLabel: axisText,
      axisLine: { onZero: true, lineStyle: { color: "#b6bec8", width: 1 } },
      splitLine: { lineStyle: { color: C.line } },
    },
    series: [
      {
        name: "Inverter limit",
        type: "line",
        data: circleCoords,
        showSymbol: false,
        silent: true,
        itemStyle: { color: C.ink },
        lineStyle: { color: C.ink, width: 1.6, type: "dashed" as const },
        z: 2,
      },
      {
        name: "Operating points",
        type: "scatter",
        symbolSize: 5,
        data: nominalPts,
        itemStyle: { color: "rgba(14, 132, 118, 0.55)" },
        z: 3,
      },
      {
        name: "Near limit (>=96%)",
        type: "scatter",
        symbolSize: 7,
        data: boundaryPts,
        itemStyle: { color: C.peak, borderColor: "#fff", borderWidth: 1 },
        z: 4,
      },
    ],
  };
}

/**
 * Power Factor Recovery chart with explicit 0.90 utility penalty threshold.
 */
export function buildPowerFactorChart(
  timestamps: string[],
  baselinePf: number[],
  optimizedPf: number[],
  selectedLabel: string
) {
  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: FONT },
    animationDuration: reducedMotion() ? 0 : 750,
    animationEasing: "cubicOut" as const,
    tooltip: { trigger: "axis", ...tooltipBase },
    legend: legendBase,
    grid: { left: 44, right: 16, top: narrow() ? 70 : 48, bottom: 32 },
    xAxis: {
      type: "category",
      data: timestamps,
      axisLine: { lineStyle: { color: C.line } },
      axisTick: { show: false },
      axisLabel: { ...axisText, hideOverlap: true },
    },
    yAxis: {
      type: "value",
      name: "Power factor",
      min: 0.45,
      max: 1.02,
      nameTextStyle: axisText,
      axisLabel: axisText,
      splitLine: { lineStyle: { color: C.line } },
    },
    series: [
      {
        name: "No battery",
        type: "line",
        data: baselinePf.map(f3),
        showSymbol: false,
        itemStyle: { color: C.peak },
        lineStyle: { color: C.peak, width: 1.2, type: "dashed" as const },
      },
      {
        name: selectedLabel,
        type: "line",
        data: optimizedPf.map(f3),
        showSymbol: false,
        itemStyle: { color: C.charge },
        lineStyle: { color: C.charge, width: 2 },
        markLine: {
          silent: true,
          symbol: "none",
          label: {
            formatter: "0.90 penalty limit",
            position: "insideEndTop",
            color: C.ink,
            fontSize: 11,
            fontFamily: FONT,
          },
          lineStyle: { color: C.ink, width: 1.3, type: "dashed" as const },
          data: [{ yAxis: 0.9 }],
        },
      },
    ],
  };
}

/**
 * Apparent Power (kVA) shaved at the utility meter + State of Charge overlay.
 */
export function buildApparentPowerChart(
  timestamps: string[],
  baselineS: number[],
  optimizedS: number[],
  socPct: number[],
  selectedLabel: string
) {
  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: FONT },
    animationDuration: reducedMotion() ? 0 : 800,
    animationEasing: "cubicOut" as const,
    tooltip: { trigger: "axis", ...tooltipBase },
    legend: legendBase,
    grid: { left: 48, right: 44, top: narrow() ? 74 : 48, bottom: 62 },
    dataZoom: [
      { type: "inside" },
      {
        type: "slider",
        height: 22,
        bottom: 6,
        borderColor: C.line,
        backgroundColor: "transparent",
        fillerColor: "rgba(20,24,29,0.06)",
        dataBackground: { lineStyle: { color: C.load }, areaStyle: { color: C.line } },
        handleStyle: { color: "#fff", borderColor: C.ink },
        textStyle: axisText,
        showDetail: false,
      },
    ],
    xAxis: {
      type: "category",
      data: timestamps,
      axisLine: { lineStyle: { color: C.line } },
      axisTick: { show: false },
      axisLabel: { ...axisText, hideOverlap: true },
    },
    yAxis: [
      {
        type: "value",
        name: "kVA",
        nameTextStyle: axisText,
        axisLabel: axisText,
        splitLine: { lineStyle: { color: C.line } },
      },
      {
        type: "value",
        name: "Charge %",
        min: 0,
        max: 100,
        nameTextStyle: axisText,
        axisLabel: axisText,
        splitLine: { show: false },
      },
    ],
    series: [
      {
        name: "No battery (kVA)",
        type: "line",
        data: baselineS.map(f1),
        showSymbol: false,
        itemStyle: { color: C.load },
        lineStyle: { color: C.load, width: 1.3, type: "dashed" as const },
      },
      {
        name: `${selectedLabel} (kVA)`,
        type: "line",
        data: optimizedS.map(f1),
        showSymbol: false,
        itemStyle: { color: C.grid },
        lineStyle: { color: C.grid, width: 1.9 },
        areaStyle: { color: "rgba(31,95,174,0.08)" },
      },
      {
        name: "State of charge (%)",
        type: "line",
        yAxisIndex: 1,
        data: socPct.map(f1),
        showSymbol: false,
        itemStyle: { color: C.charge },
        lineStyle: { color: C.charge, width: 1.4 },
      },
    ],
  };
}

export function extractChartSeries(
  records: PQTraceRecord[],
  pqPoints: [number, number][],
  sMaxKva: number,
  override: Counterfactual4QChartPayload | null
) {
  if (override) {
    return {
      sMaxKva: override.s_max_kva,
      timestamps: override.timestamps,
      baselineS: override.baseline_s_kva,
      optimizedS: override.optimized_s_kva,
      baselinePf: override.baseline_pf,
      optimizedPf: override.optimized_pf,
      socPct: override.soc_pct,
      pqPoints: override.pq_circle_points,
    };
  }
  return {
    sMaxKva,
    timestamps: records.map((r) => r.timestamp.slice(5)),
    baselineS: records.map((r) => r.baseline_s_kva ?? r.actual_s_kva),
    optimizedS: records.map((r) => r.s_grid_kva),
    baselinePf: records.map((r) => r.baseline_pf ?? r.pf_grid),
    optimizedPf: records.map((r) => r.pf_grid),
    socPct: records.map((r) => r.soc_pct),
    pqPoints,
  };
}

/**
 * Day-1 Cold-Start zero-shot quantile forecast (P10, P50, P90 active power + Q50 reactive power).
 */
export function buildColdStartChart(forecast: ColdStartForecastResponse["forecast"]) {
  const n = forecast.p50.length;
  const xLabels = Array.from({ length: n }, (_, i) => {
    const mins = (i + 1) * 15;
    const h = String(Math.floor(mins / 60)).padStart(2, "0");
    const m = String(mins % 60).padStart(2, "0");
    return `+${h}:${m}`;
  });

  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: FONT },
    animationDuration: reducedMotion() ? 0 : 750,
    animationEasing: "cubicOut" as const,
    tooltip: { trigger: "axis", ...tooltipBase },
    legend: legendBase,
    grid: { left: 48, right: 16, top: narrow() ? 70 : 48, bottom: 32 },
    xAxis: {
      type: "category",
      data: xLabels,
      axisLine: { lineStyle: { color: C.line } },
      axisTick: { show: false },
      axisLabel: { ...axisText, hideOverlap: true },
    },
    yAxis: {
      type: "value",
      name: "kW / kVAr",
      nameTextStyle: axisText,
      axisLabel: axisText,
      splitLine: { lineStyle: { color: C.line } },
    },
    series: [
      {
        name: "Active P90 bound (kW)",
        type: "line",
        data: forecast.p90.map(f1),
        showSymbol: false,
        itemStyle: { color: C.risk },
        lineStyle: { color: C.risk, width: 1.2, type: "dashed" as const },
      },
      {
        name: "Active P50 median (kW)",
        type: "line",
        data: forecast.p50.map(f1),
        showSymbol: false,
        itemStyle: { color: C.grid },
        lineStyle: { color: C.grid, width: 2 },
        areaStyle: { color: "rgba(31, 95, 174, 0.08)" },
      },
      {
        name: "Active P10 bound (kW)",
        type: "line",
        data: forecast.p10.map(f1),
        showSymbol: false,
        itemStyle: { color: C.load },
        lineStyle: { color: C.load, width: 1.1, type: "dotted" as const },
      },
      {
        name: "Reactive Q50 median (kVAr)",
        type: "line",
        data: forecast.q50.map(f1),
        showSymbol: false,
        itemStyle: { color: C.charge },
        lineStyle: { color: C.charge, width: 1.6 },
      },
    ],
  };
}