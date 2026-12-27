import type { MarketPVADRResponse } from "../types";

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
const f1 = (n: number) => Number(n.toFixed(1));
const f3 = (n: number) => Number(n.toFixed(3));

export function buildMarketDispatchChart(payload: MarketPVADRResponse["chart_payload"]) {
  // Build markArea intervals for the active OpenADR event window
  const adrAreas: [{ xAxis: number }, { xAxis: number }][] = [];
  let start: number | null = null;
  payload.adr_active.forEach((active, idx) => {
    if (active && start === null) start = idx;
    if (!active && start !== null) {
      adrAreas.push([{ xAxis: start }, { xAxis: idx - 1 }]);
      start = null;
    }
  });
  if (start !== null) adrAreas.push([{ xAxis: start }, { xAxis: payload.adr_active.length - 1 }]);

  const axisText = { color: C.mute, fontSize: 11, fontFamily: FONT };

  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: FONT },
    animationDuration: reducedMotion() ? 0 : 750,
    animationEasing: "cubicOut" as const,
    tooltip: {
      trigger: "axis",
      backgroundColor: C.ink,
      borderWidth: 0,
      padding: [10, 14],
      textStyle: { color: "#fff", fontSize: 12, fontFamily: FONT },
    },
    legend: {
      top: 0,
      left: 0,
      icon: "roundRect",
      itemWidth: 12,
      itemHeight: 4,
      itemGap: 16,
      textStyle: axisText,
    },
    grid: { left: 48, right: 48, top: narrow() ? 78 : 48, bottom: 62 },
    dataZoom: [
      { type: "inside" },
      {
        type: "slider",
        height: 22,
        bottom: 6,
        borderColor: C.line,
        backgroundColor: "transparent",
        fillerColor: "rgba(20,24,29,0.06)",
        handleStyle: { color: "#fff", borderColor: C.ink },
        textStyle: axisText,
        showDetail: false,
      },
    ],
    xAxis: {
      type: "category",
      data: payload.timestamps,
      axisLine: { lineStyle: { color: C.line } },
      axisTick: { show: false },
      axisLabel: { ...axisText, hideOverlap: true },
    },
    yAxis: [
      {
        type: "value",
        name: "kVA / kW",
        nameTextStyle: axisText,
        axisLabel: axisText,
        splitLine: { lineStyle: { color: C.line } },
      },
      {
        type: "value",
        name: "Spot $/kWh",
        min: 0,
        nameTextStyle: axisText,
        axisLabel: axisText,
        splitLine: { show: false },
      },
    ],
    series: [
      {
        name: "No PV / no battery (kVA)",
        type: "line",
        data: payload.baseline_s_kva.map(f1),
        showSymbol: false,
        itemStyle: { color: C.load },
        lineStyle: { color: C.load, width: 1.2, type: "dashed" as const },
      },
      {
        name: "Optimized grid (kVA)",
        type: "line",
        data: payload.optimized_s_kva.map(f1),
        showSymbol: false,
        itemStyle: { color: C.grid },
        lineStyle: { color: C.grid, width: 1.9 },
        areaStyle: { color: "rgba(31, 95, 174, 0.08)" },
        markArea:
          adrAreas.length > 0
            ? {
                silent: true,
                itemStyle: { color: "rgba(217, 72, 15, 0.12)" },
                label: {
                  show: true,
                  position: "insideTop",
                  formatter: "ADR event",
                  color: C.ink,
                  fontSize: 11,
                  fontFamily: FONT,
                },
                data: adrAreas,
              }
            : undefined,
      },
      {
        name: "Solar PV (kW)",
        type: "line",
        data: payload.pv_kw.map(f1),
        showSymbol: false,
        itemStyle: { color: C.risk },
        lineStyle: { color: C.risk, width: 1.6 },
        areaStyle: { color: "rgba(201, 138, 6, 0.10)" },
      },
      {
        name: "Spot price ($/kWh)",
        type: "line",
        yAxisIndex: 1,
        step: "end",
        data: payload.spot_price.map(f3),
        showSymbol: false,
        itemStyle: { color: C.peak },
        lineStyle: { color: C.peak, width: 1.2, type: "dotted" as const },
      },
    ],
  };
}