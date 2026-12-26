# Steel EMS design system

Read this before adding or changing any page, component or animation. It describes the dashboard (`src/App.tsx`, `src/dashboard.css`) and the landing page (`src/landing/`). If code and this file disagree, fix one of them in the same change.

## 1. Direction

An industrial control room for a steel plant: cool grey surfaces, graphite ink, and colour that always means something electrical. The product's one idea is that a single 15-minute spike sets the month's bill, and a battery cuts it. Every page should connect back to that.

- Show the plant, the meter, the battery or the data. No abstract shapes used as decoration.
- State results plainly, with their conditions (holdout period, battery size, simulated).
- One memorable element per page. Keep the rest quiet.

## 2. Colour

### Core tokens

| Token | Hex | Use |
| --- | --- | --- |
| `--bg` | `#eef0f2` | Page background |
| `--surface` | `#ffffff` | Panels, selected controls |
| `--ink` | `#14181d` | Text, dark sections, primary buttons |
| `--mute` | `#5d6672` | Secondary text on light |
| `--on-dark` | `#aab3bf` | Secondary text on ink |
| `--line` | `#e1e4e8` | Borders and chart grid lines |

### Meaning colours

| Token | Hex | Means |
| --- | --- | --- |
| `--hot` | `#ff6b2c` | Spike or excess, on dark backgrounds |
| `--peak` | `#d9480f` | Peak, demand charge or error, on light backgrounds |
| `--charge` | `#0e8476` | Battery, healthy state, on light backgrounds |
| battery (dark) | `#17b29f` | Battery on dark backgrounds and in 3D |
| `--grid` | `#1f5fae` | Grid import in charts, focus ring on light |
| risk | `#c98a06` | P90 forecast line in charts |

Rules:
- Orange is never decoration. If nothing is peaking, costing or failing, don't use it. The one exception is the landing page's main "Open the dashboard" button and its focus and selection colour.
- Teal always means the battery or a healthy connection.
- On light backgrounds, use `--peak` only for large or bold text (18.66px bold or 24px and up), or add a label. It is slightly under the 4.5:1 contrast needed for small text.
- `--charge` passes for small text on white, not on `--bg`.
- Never rely on colour alone. Add a label, legend, pattern or line style.
- Dark borders are `#2c333d`. Raised dark controls are `#262d36`.

## 3. Type

One family: **Archivo** (variable width and weight), with `system-ui` as the fallback. Use `font-variant-numeric: tabular-nums` everywhere. Monospace is for code blocks only.

| Role | Landing | Dashboard | Weight | Width |
| --- | --- | --- | --- | --- |
| H1 | `clamp(38px, 5.6vw, 76px)` | `clamp(28px, 4vw, 42px)` | 700 | 116 to 118% |
| H2 | `clamp(28px, 3.8vw, 46px)` | 17px | 700 / 650 | 110 to 116% |
| H3 | 19px | 14px | 650 | normal to 116% |
| Body | 16px / 1.6 | 14px / 1.5 | 400 | 100% |
| Small | 13px | 12.5px | 400 to 600 | 100% |

- Headlines: line height 1.08, tracking about -0.025em, `text-wrap: balance`.
- Body text: at most about 65 characters wide.
- Sentence case. No all-caps labels, no small label above a heading, no single coloured word added for flair. A coloured figure is fine when the colour carries meaning.

## 4. Layout and shape

- Content width: 1240px (dashboard), 1180px (landing). Side padding 28px, then 16 to 20px on phones.
- Landing sections: 128px top and bottom, 88px on phones.
- Spacing steps: 4, 8, 12, 16, 20, 24, 32, 48, 64, 72, 128.
- Radius: 2 to 3px bars, 7px segmented items, 8px buttons and inputs, 10px segmented tracks and alerts, 12px dashboard panels, 16px hero and landing panels.
- Depth comes from borders and background changes. The only shadow is on the sliding selection pill.
- Don't build rows of identical cards. Use a list, table, split layout or rules.
- Breakpoints: dashboard 920px and 640px, landing 860px.

## 5. Components

| Need | Use | Notes |
| --- | --- | --- |
| Switch views or options | `Segmented` (dashboard), `Choice` (landing) | Buttons with `aria-pressed` |
| Headline number | `.ems-hero-figure` with `Num` | Counts from the old value to the new |
| Supporting metrics | `.ems-facts` with `Fact` | A ruled strip, not cards |
| Grouped content | `.ems-panel`, `.panel` | 1px border, white |
| Comparison | `.ems-bar`, `.rank`, `.meter` | Bars start at zero |
| Data | `table` inside `.ems-scroll` | Right-align numbers |
| Action | `.ems-btn`, `.btn` | One primary action per area |
| Failure | `.ems-alert` with a Retry button | Say what failed and what to do |

Every data view needs loading, empty, error and out-of-date states.

## 6. Motion

Motion either explains the system or confirms what the user did. If you can't say which, leave it out.

### Tokens

| Use | Duration | Easing |
| --- | --- | --- |
| Press | 120 to 140ms, `scale(0.97)` | ease-out |
| Hover and colour | 150 to 200ms | ease |
| Text or panel change | 180ms out, 300ms in | `--ease` |
| Selection pill | 420ms | `--ease` |
| Bars and counts | 700 to 1200ms | `--ease` or GSAP `expo.out` |
| Scroll-linked | follows scroll, `scrub` 0.4 to 0.6 | `none` |

`--ease` for new work is `cubic-bezier(0.23, 1, 0.32, 1)`.

### Rules

- Animate `transform` and `opacity`. Existing exceptions: the colour of controls, and the width of the dashboard's peak bars.
- No `ease-in` on interface elements, no `scale(0)`, no `transition: all`.
- No fade-and-slide-up on every section, and no hover lift on cards.
- At most one large scroll sequence per page.
- Put hover effects behind `@media (hover: hover) and (pointer: fine)` on new work.
- Reduced motion shows the finished state with all the same content. Test it.

### Tools

| Job | Tool |
| --- | --- |
| Hover, press, toggles | CSS transitions |
| Scroll stories and sequences | GSAP with `useGSAP` and `ScrollTrigger`, scoped to a ref |
| Reordering or swapping content | `document.startViewTransition` with `flushSync`, with an instant fallback |
| 3D | Three.js, in its own module like `scene.ts` |

Don't add another animation library without a reason these can't meet.

## 7. 3D scenes

- Subjects: melt shop, arc furnace, ladle, grid pylon, transformer, battery container, racks, modules, cells, inverter. Model real equipment.
- Materials: matte to semi-metal steel, white enclosures, yellow cranes and arms (`#d9a01c`), orange only for molten metal and surges, teal for the battery. Background and fog `#14181d`.
- Flow along cables shows direction: white for grid, orange for surge, teal for battery.
- Parts separate in a logical order, outside to inside: enclosure, racks, modules, cells. They go back the way they came.
- Labels are HTML placed over the canvas, not text inside the scene.
- Keep text on a calm area with a gradient behind it. Check that the model never fights the headline.
- Cap pixel ratio at 2, pause when off screen, and dispose of geometry, materials and textures on unmount.
- Provide a canvas `aria-label`, and keep the story readable if WebGL fails.
- Say when a model or data shape is illustrative.

## 8. Words

- Plain verbs, short sentences, the plant's vocabulary: peak, demand charge, charge, discharge.
- Buttons say what happens: "Run optimisation", "Open dashboard". Keep the same name throughout.
- Numbers carry units: `534.0 kW`, `500 kWh`, `$0.26 per kWh`. Peak to one decimal, dashboard money in whole dollars.
- Figures come from the API or `src/landing/data.ts`, not typed into components. Some landing copy still repeats figures from the README, so search for a number before changing it.
- Don't claim more than was tested: results are simulated on a November to December holdout.

## 9. Adding a page

1. Write one sentence: who it's for and what they should learn or do.
2. Choose a mode. **Explain** (landing-style: large type, one scroll story) or **Operate** (dashboard-style: dense, fast, little motion).
3. Reuse the tokens and components above before making new ones.
4. Give it its own folder and stylesheet, with class names scoped under one root class.
5. Don't import `landing.css` into the dashboard. It resets margins and styles bare headings for the whole page. Likewise, don't assume `.ems-*` styles exist on the landing page.
6. Load Archivo in the page's HTML.

### Before merging

- [ ] Works at 390px and 1440px with no sideways scroll
- [ ] Keyboard reaches every control and focus is visible
- [ ] Reduced motion checked
- [ ] Loading, empty and error states exist
- [ ] Each animation explains or confirms something
- [ ] Figures match their source
- [ ] `npx tsc --noEmit` and the build pass

## 10. Known differences to clean up

These exist in the current code. Don't copy them into new work.

- Tokens are declared twice (`.ems` in `dashboard.css`, `:root` in `landing.css`). Move them to a shared `tokens.css` when a third page appears.
- The dashboard's `--ease` is `cubic-bezier(0.22, 1, 0.36, 1)`, slightly different from the landing page's.
- Some dashboard hover effects aren't gated for touch screens.
- The current table row uses a left inset stripe. For new work, use a background tint and weight.
- Chart and 3D colours are written as hex values in `App.tsx` and `scene.ts`, so a token change must be made there too.