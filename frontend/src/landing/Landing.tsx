import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { useGSAP } from "@gsap/react";
import { CONTROLLERS, DASHBOARD_URL, DEMAND_RATE, ITERATIONS, PEAK_AFTER, PEAK_BEFORE, RUN, SIZES } from "./data";
import { createScene, LABELS } from "./scene";

gsap.registerPlugin(useGSAP, ScrollTrigger);

const usd = (n: number) => `$${Math.round(n).toLocaleString("en-US")}`;
const MOTION_OK = "(prefers-reduced-motion: no-preference)";

/* Native View Transitions; browsers without it just update instantly */
function transition(update: () => void) {
  if (!document.startViewTransition || !window.matchMedia(MOTION_OK).matches) return update();
  document.startViewTransition(() => flushSync(update));
}

export default function Landing() {
  return (
    <>
      <header className="nav">
        <a className="brand" href="#top">
          <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
            <rect width="28" height="28" rx="6" fill="#fff" />
            <path d="M5 21 L10 10 H18 L23 19" fill="none" stroke="#14181d" strokeWidth="2" strokeLinejoin="round" />
            <path d="M5 10 H23" stroke="#ff6b2c" strokeWidth="2" />
          </svg>
          Steel EMS
        </a>
        <nav aria-label="Page">
          <a href="#how">How it works</a>
          <a href="#results">Results</a>
          <a href="#run">Run it</a>
        </nav>
        <a className="btn light" href={DASHBOARD_URL}>Open dashboard</a>
      </header>
      <main id="top">
        <Story />
        <Bill />
        <How />
        <Forecast />
        <Benchmark />
        <Sizing />
        <Limits />
        <Run />
      </main>
      <footer className="foot">
        <h2>See the battery work, week by week.</h2>
        <a className="btn hot" href={DASHBOARD_URL}>Open the dashboard</a>
        <p>Data: UCI Steel Industry Energy Consumption, dataset #851. Results are from simulation on the Nov–Dec holdout.</p>
      </footer>
    </>
  );
}

const BEATS = [
  {
    at: 0,
    title: "One spike sets the whole month’s bill.",
    text: "Steel EMS puts a battery and a load forecast behind a steel plant’s meter to shave its peak demand.",
  },
  {
    at: 0.12,
    title: "The furnace fires. The meter remembers.",
    text: `The utility charges $${DEMAND_RATE} for every kW of the month’s highest quarter-hour. Without a battery that averaged ${PEAK_BEFORE} kW.`,
  },
  {
    at: 0.34,
    title: "A battery waits behind the meter.",
    text: "It charges overnight and at weekends at $0.08 per kWh, well under the $0.26 afternoon rate.",
  },
  {
    at: 0.52,
    title: "Open it up.",
    text: "500 kWh of cells in racks, a 250 kW inverter between them and the plant, and cooling on top.",
  },
  {
    at: 0.83,
    title: "Then it takes the surge.",
    text: `The battery covers the top of the furnace load. The average monthly peak drops to ${PEAK_AFTER} kW.`,
  },
];

function Story() {
  const root = useRef<HTMLElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const tags = useRef<(HTMLSpanElement | null)[]>([]);
  const [beat, setBeat] = useState(0);
  const [noGl, setNoGl] = useState(false);

  useGSAP(
    () => {
      let scene: ReturnType<typeof createScene>;
      try {
        scene = createScene(canvas.current!, ({ labels }) => {
          labels.forEach((l, i) => {
            const el = tags.current[i];
            if (!el) return;
            const half = el.offsetWidth / 2;
            const x = Math.min(Math.max(l.x, half + 8), canvas.current!.clientWidth - half - 8);
            el.style.opacity = String(l.show);
            el.style.transform = `translate(${x}px, ${l.y}px) translate(-50%, -100%)`;
          });
        });
      } catch {
        setNoGl(true);
        return;
      }
      const mm = gsap.matchMedia();
      mm.add(MOTION_OK, () => {
        const scroll = { p: 0 };
        gsap.to(scroll, {
          p: 1,
          ease: "none",
          scrollTrigger: { trigger: root.current, start: "top top", end: "bottom bottom", scrub: 0.6 },
          onUpdate: () => {
            scene.setProgress(scroll.p);
            setBeat(BEATS.reduce((on, b, i) => (scroll.p >= b.at ? i : on), 0));
          },
        });
        gsap.from(".beat:first-child > *", { yPercent: 40, opacity: 0, duration: 0.8, ease: "expo.out", stagger: 0.08 });
      });
      mm.add("(prefers-reduced-motion: reduce)", () => scene.setStill(0.7));
      return () => scene.dispose();
    },
    { scope: root }
  );

  return (
    <section className={`story ${noGl ? "no-gl" : ""}`} ref={root}>
      <div className="stage">
        <div className="view">
          <canvas ref={canvas} role="img" aria-label="3D model of a steel plant: grid lines, an electric arc furnace, and a battery container that opens into racks, cells and an inverter." />
          {LABELS.map((label, i) => (
            <span className="tag" key={label} aria-hidden="true" ref={(el) => { tags.current[i] = el; }}>
              {label}
            </span>
          ))}
        </div>
        <div className="beats">
          {BEATS.map((b, i) => {
            const Title = i === 0 ? "h1" : "h2";
            return (
              <div key={b.title} className={`beat ${i === beat ? "is-on" : i < beat ? "is-past" : ""}`}>
                <Title>{b.title}</Title>
                <p>{b.text}</p>
              </div>
            );
          })}
        </div>
        <div className="legend">
          <p>
            <span><i className="k-grid" />Grid power</span>
            <span><i className="k-spike" />Furnace surge</span>
            <span><i className="k-batt" />Battery power</span>
          </p>
          <p>Illustrative model. Peak values are benchmark results.</p>
        </div>
      </div>
    </section>
  );
}

function Bill() {
  const root = useRef<HTMLElement>(null);
  const figure = useRef<HTMLSpanElement>(null);
  const monthly = PEAK_BEFORE * DEMAND_RATE;

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add(MOTION_OK, () => {
        const n = { v: 0 };
        gsap.to(n, {
          v: monthly,
          duration: 1.2,
          ease: "expo.out",
          scrollTrigger: { trigger: figure.current, start: "top 82%", once: true },
          onStart: () => { figure.current!.textContent = usd(0); },
          onUpdate: () => { figure.current!.textContent = usd(n.v); },
        });
      });
    },
    { scope: root }
  );

  return (
    <section className="wrap bill" ref={root}>
      <h2>
        A {PEAK_BEFORE} kW peak costs <span className="hot-text" ref={figure}>{usd(monthly)}</span> a month before a single kWh is counted.
      </h2>
      <p>
        An arc furnace idles below 20 kW for more than half the day, then surges past 600 kW. Time-of-use pricing rewards
        moving energy to cheap hours. The demand charge punishes one unlucky quarter-hour. A controller has to handle both at once.
      </p>
    </section>
  );
}

const STAGES = [
  { title: "Forecast", text: "Two quantile XGBoost models predict the next 24 hours in 15-minute steps: one for the first hour, one for the rest. Conformal calibration gives a P10, P50 and P90 band.", detail: "P10 / P50 / P90, 96 steps" },
  { title: "Plan", text: "Every hour, the HiGHS solver plans the next 24. It weighs energy price, demand charge, battery wear and the charge to keep in reserve.", detail: "Rolling-horizon LP/MILP" },
  { title: "Hold the cap", text: "Every 15 minutes a tracker compares live load with the peak target, then curtails charging or raises discharge. Forecasts miss furnace spikes; this catches them.", detail: "Closed loop at meter speed" },
];

function How() {
  const root = useRef<HTMLElement>(null);
  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add(MOTION_OK, () => {
        const tl = gsap.timeline({
          defaults: { ease: "none" },
          scrollTrigger: { trigger: ".stages", start: "top 75%", end: "bottom 55%", scrub: 0.4 },
        });
        tl.fromTo(".rail i", { scaleY: 0 }, { scaleY: 1, duration: 3 }, 0);
        gsap.utils.toArray<HTMLElement>(".dot").forEach((dot, i) =>
          tl.fromTo(dot, { backgroundColor: "#eef0f2" }, { backgroundColor: "#14181d", duration: 0.2 }, i * 1.2)
        );
      });
    },
    { scope: root }
  );
  return (
    <section className="wrap how" id="how" ref={root}>
      <div className="head">
        <h2>Forecast, then optimise, then watch the meter.</h2>
        <p>Running the plan open-loop lost to a simple rule on peak shaving: 596 kW against 557 kW. The third step fixed that.</p>
      </div>
      <ol className="stages">
        <li className="rail" aria-hidden="true"><i /></li>
        {STAGES.map((s) => (
          <li key={s.title}>
            <span className="dot" />
            <h3>{s.title}</h3>
            <p>{s.text}</p>
            <small>{s.detail}</small>
          </li>
        ))}
      </ol>
    </section>
  );
}

function Choice<T extends string>({ label, options, value, onPick }: { label: string; options: { id: T; name: string }[]; value: T; onPick: (id: T) => void }) {
  return (
    <div className="choice" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.id} aria-pressed={o.id === value} onClick={() => onPick(o.id)}>
          {o.name}
        </button>
      ))}
    </div>
  );
}

function Forecast() {
  const [id, setId] = useState("v3");
  const v = ITERATIONS.find((i) => i.id === id)!;
  const rows = [
    ["15 minutes ahead", v.m15],
    ["1 hour ahead", v.h1],
    ["Full 24 hours", v.h24],
  ] as const;
  return (
    <section className="wrap split">
      <div className="head">
        <h2>Three tries at the forecast.</h2>
        <p>Error analysis on September and October drove each change. Pick a version to compare.</p>
        <Choice label="Forecast version" options={ITERATIONS} value={id} onPick={setId} />
        <p className="what">{v.what}</p>
      </div>
      <div className="panel">
        <h3>Forecast error (wMAPE, lower is better)</h3>
        {rows.map(([name, value]) => (
          <div className="meter" key={name}>
            <span>{name}</span>
            <b>{v.approx && value !== v.h24 ? "about " : ""}{value}%</b>
            <div><i style={{ transform: `scaleX(${value / 40})` }} /></div>
          </div>
        ))}
        <p className="cover">
          The calibrated 80% band actually contained <strong>{v.cover}%</strong> of readings.
        </p>
      </div>
    </section>
  );
}

const METRICS = [
  { id: "total", name: "Two-month bill", key: "total", max: 46777.16, fmt: usd, note: "Lower is better." },
  { id: "peak", name: "Average peak", key: "peak", max: 612.7, fmt: (n: number) => `${n.toFixed(1)} kW`, note: "Lower is better." },
  { id: "saved", name: "Savings", key: "pct", max: 22.98, fmt: (n: number) => `${n}%`, note: "Higher is better, against no battery." },
] as const;

function Benchmark() {
  const [id, setId] = useState<(typeof METRICS)[number]["id"]>("total");
  const metric = METRICS.find((m) => m.id === id)!;
  const sorted = [...CONTROLLERS].sort((a, b) =>
    metric.key === "pct" ? b.pct - a.pct : a[metric.key] - b[metric.key]
  );
  const list = useRef<HTMLOListElement>(null);
  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add(MOTION_OK, () => {
        gsap.from(".bar i", { scaleX: 0, transformOrigin: "left center", duration: 0.9, ease: "expo.out", stagger: 0.06, clearProps: "transform", scrollTrigger: { trigger: list.current, start: "top 80%", once: true } });
      });
    },
    { scope: list }
  );
  return (
    <section className="dark" id="results">
      <div className="wrap">
        <div className="head">
          <h2>10.35% off the bill, more than twice what a rule-based controller saves.</h2>
          <p>Default 500 kWh / 250 kW battery, November to December holdout. The oracle knows the future and marks the ceiling.</p>
        </div>
        <Choice label="Measure" options={[...METRICS]} value={id} onPick={(next) => transition(() => setId(next))} />
        <ol className="rank" ref={list}>
          {sorted.map((c) => (
            <li key={c.id} className={c.ours ? "ours" : c.ceiling ? "ceiling" : ""} style={{ viewTransitionName: `c-${c.id}` }}>
              <span>{c.name}</span>
              <div className="bar"><i style={{ width: `${(c[metric.key] / metric.max) * 100}%` }} /></div>
              <b>{metric.fmt(c[metric.key])}</b>
            </li>
          ))}
        </ol>
        <p className="fine">{metric.note}</p>
      </div>
    </section>
  );
}

function Sizing() {
  const [price, setPrice] = useState<"450" | "320">("450");
  const years = (s: (typeof SIZES)[number]) => (s.kwh * Number(price)) / s.yearly;
  return (
    <section className="wrap split">
      <div className="head">
        <h2>The smallest battery pays back first.</h2>
        <p>
          A smaller inverter also held the peak better: at 750 kWh, 150 kW reached 496.0 kW while 250 kW reached 533.2 kW,
          because it could not drain the tank as fast before a long surge.
        </p>
        <Choice label="Installed cost per kWh" value={price} onPick={setPrice} options={[{ id: "450", name: "$450 per kWh" }, { id: "320", name: "$320 per kWh (2026 LFP)" }]} />
      </div>
      <div className="panel">
        <h3>Years to simple payback</h3>
        {SIZES.map((s) => (
          <div className="meter" key={`${s.kwh}-${s.kw}`}>
            <span>{s.kwh} kWh / {s.kw} kW</span>
            <b>{years(s).toFixed(2)}</b>
            <div><i className={s.kwh === 250 ? "best" : ""} style={{ transform: `scaleX(${years(s) / 10})` }} /></div>
          </div>
        ))}
        <p className="cover">Cost divided by annual savings from the quantile MPC sizing sweep.</p>
      </div>
    </section>
  );
}

function Limits() {
  return (
    <section className="wrap limits">
      <h2>What these numbers don’t show.</h2>
      <dl>
        <div>
          <dt>Simulated, not installed</dt>
          <dd>One plant’s meter data and a battery model with 95% charge and discharge efficiency. No hardware has run this.</dd>
        </div>
        <div>
          <dt>Two months of testing</dt>
          <dd>Annual figures are scaled up from November and December, so other seasons are untested.</dd>
        </div>
        <div>
          <dt>Room left on the table</dt>
          <dd>Perfect foresight would reach a 367 kW peak and 22.98% savings. Day-ahead error stays near 35% without a production schedule.</dd>
        </div>
      </dl>
    </section>
  );
}

function Run() {
  const [state, setState] = useState<"idle" | "done" | "fail">("idle");
  useEffect(() => {
    if (state === "idle") return;
    const t = setTimeout(() => setState("idle"), 1800);
    return () => clearTimeout(t);
  }, [state]);
  return (
    <section className="wrap split" id="run">
      <div className="head">
        <h2>Run it yourself.</h2>
        <p>You need Python 3.11 or newer and Node 18 or newer. The API serves its docs at localhost:8000/docs.</p>
      </div>
      <div className="code">
        <button
          onClick={() => {
            if (!navigator.clipboard) return setState("fail");
            navigator.clipboard.writeText(RUN).then(() => setState("done"), () => setState("fail"));
          }}
        >
          {state === "done" ? "Copied" : state === "fail" ? "Select and copy" : "Copy"}
        </button>
        <pre tabIndex={0}>{RUN}</pre>
      </div>
    </section>
  );
}
