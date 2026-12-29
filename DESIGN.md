# DocTrace Design Direction (`DESIGN.md`)

## Product Identity
- **Product:** DocTrace: Hybrid Search RAG & Retrieval Evaluation Workbench
- **Dial:** `ENERGY 2 / RHYTHM 2 / MOTION 1`
- **Visual Language:** Archival Verification Lab: crisp editorial paper surfaces in light mode and high-legibility slate surfaces in dark mode, paired with monospaced citation coordinates and tabular metric readouts.
- **Design Read:** Reading this as a technical verification workbench for search and ML engineers, in an archival verification lab style, dial `ENERGY 2 / RHYTHM 2 / MOTION 1`.

## Design Decisions & Rationale (R-31)
1. **Color Palette (<= 3 core + 1 accent):**
   - Light canvas `#F8F7F4` (warm archival paper), elevated surface `#FFFFFF`, primary ink `#17191E`, secondary ink `#4B5260`, structural border `#788292` (non-text >= 3:1), accent `#0F52BA` (cobalt verification ink), semantic pass `#0D6E4F` on `#ECFDF5`, semantic fail `#B42318` on `#FEF2F2`.
   - Dark canvas `#111317`, elevated surface `#1A1D24`, primary ink `#F1F3F6`, secondary ink `#A9B2C0`, structural border `#768092`, accent `#7AAEFF`, semantic pass `#6EE7B7` on `#0E2920`, semantic fail `#FCA5A5` on `#2D1417`.
   - *Reason:* Neutral paper/slate grounds prevent visual fatigue while reading long technical passages; cobalt accent signals the active query/verification path without neon glare.
2. **Theme Support:**
   - `<meta name="color-scheme" content="light dark">` mapped to CSS `color-scheme: light dark` and `light-dark()` tokens, with a two-state header toggle persisted in `localStorage` and applied inline before paint to prevent FOUC.
   - *Reason:* Engineers inspect retrieval traces in both bright offices and dark terminals; both themes share verified WCAG AA >= 4.5:1 text contrast and >= 3:1 boundary contrast.
3. **Typography:**
   - System UI humanist sans stack (`"IBM Plex Sans", "Segoe UI", system-ui, sans-serif`) for queries, prose, and labels; monospace (`"IBM Plex Mono", ui-monospace, monospace`) with `font-variant-numeric: tabular-nums` exclusively for chunk IDs, `[doc:chunk]` citation coordinates, and latency/score metrics.
   - *Reason:* Separates human-readable documentation excerpts from machine-verifiable coordinates and comparable metric columns.
4. **Layout & Rhythm (`RHYTHM 2`):**
   - Single-row compact header with corpus status + theme toggle, followed by an asymmetric two-zone primary workspace: search query & hit provenance stream on the left, live citation faithfulness check & native `<dialog>` chunk inspector on demand, and a full-width responsive evaluation scorecard table (`@container` stacked cards below 640px) below.
   - *Reason:* Matches the engineer's two distinct jobs (debugging a single query trace vs comparing BM25/Dense/Hybrid benchmark metrics) without a generic 4-card template grid.
5. **Motion (`MOTION 1`):**
   - Subtle hover/active transitions (`120ms ease`) and native `<dialog>` entry only; zero infinite pulses, zero scroll-jacking.
   - *Reason:* Diagnostic tools must stay calm and predictable when comparing ranked results.
