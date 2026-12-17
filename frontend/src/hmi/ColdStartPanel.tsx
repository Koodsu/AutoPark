import { useApp } from "../store/store";

/** Depart mission (cold start): what the parked map vouches for and what is being done. */
export function ColdStartPanel() {
  const cs = useApp((s) => s.frame?.cold_start ?? null);
  const rig = useApp((s) => s.frame?.rig ?? "");
  const handback = useApp((s) => s.frame?.handback_reason ?? null);
  const contacts = useApp((s) => s.frame?.metrics.contacts ?? 0);
  if (!cs) return null;
  const memory = cs.memory_restored
    ? `restored, free-space trust ${(cs.memory_trust * 100).toFixed(0)}%`
    : "not available";
  return (
    <section className="panel" data-testid="cold-start">
      <h3>Cold start</h3>
      <dl className="kv">
        <dt>camera rig</dt>
        <dd>{rig.replaceAll("_", " ")}</dd>
        <dt>parked map</dt>
        <dd>{memory}</dd>
        <dt>sentry</dt>
        <dd>{cs.sentry ? "on" : "off"}</dd>
        <dt>unknown near car</dt>
        <dd data-testid="unknown-count">{cs.unknown_cells.length} cells</dd>
        <dt>unverified on way out</dt>
        <dd data-testid="unverified-count">{cs.unverified_cells.length} cells</dd>
        <dt>contacts (sim truth)</dt>
        <dd data-testid="contacts">{contacts}</dd>
      </dl>
      {cs.reveal_purpose && (
        <p className="muted" data-testid="reveal-purpose">
          Reveal: {cs.reveal_purpose}
        </p>
      )}
      {handback && <p className="error">{handback}</p>}
      <p className="legend">
        <span className="swatch unknown" /> UNKNOWN (treated as occupied)
        <span className="swatch unverified" /> unverified, on the way out
      </p>
    </section>
  );
}
