import { useEffect, useState } from "react";
import type { ScenarioSummary, UserSettings } from "../generated/protocol";
import { client } from "../session";
import { appStore } from "../store/store";

type Rig = "hw4_no_bumper" | "hw4_bumper" | "hw4_bumper_radar";

const RIGS: { id: Rig; label: string }[] = [
  { id: "hw4_no_bumper", label: "HW4, no bumper cam" },
  { id: "hw4_bumper", label: "HW4 + bumper cam" },
  { id: "hw4_bumper_radar", label: "HW4 + bumper cam + radar" },
];

interface Props {
  settings: UserSettings | null;
}

export function ScenarioPicker({ settings }: Props) {
  const [scenarios, setScenarios] = useState<ScenarioSummary[]>([]);
  const [scenario, setScenario] = useState("");
  const [system, setSystem] = useState<"parkpilot" | "baseline">("parkpilot");
  const [seed, setSeed] = useState(0);
  const [rig, setRig] = useState<Rig>("hw4_no_bumper");
  const [sentry, setSentry] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    client
      .listScenarios()
      .then((list) => {
        setScenarios(list);
        const fromUrl = new URLSearchParams(window.location.search).get("scenario");
        setScenario(fromUrl && list.some((s) => s.id === fromUrl) ? fromUrl : (list[0]?.id ?? ""));
      })
      .catch((e: unknown) => setError(String(e)));
  }, []);

  const start = () => {
    setError("");
    appStore.getState().reset();
    const coldStart = scenarios.find((s) => s.id === scenario)?.cold_start ?? false;
    const req = {
      scenario_id: scenario,
      system,
      seed,
      settings: settings ?? null,
      rig,
      sentry: coldStart && sentry,
    };
    client.startRun(req).catch((e: unknown) => setError(String(e)));
  };

  const current = scenarios.find((s) => s.id === scenario);
  return (
    <section className="panel">
      <h3>Scenario</h3>
      <div className="row">
        <select
          value={scenario}
          onChange={(e) => setScenario(e.target.value)}
          data-testid="scenario"
        >
          {scenarios.map((s) => (
            <option key={s.id} value={s.id}>
              {s.id} ({s.complaints.join(", ")})
            </option>
          ))}
        </select>
        <div className="toggle" role="radiogroup" aria-label="system">
          {(["parkpilot", "baseline"] as const).map((s) => (
            <button
              key={s}
              type="button"
              className={s === system ? "on" : ""}
              onClick={() => setSystem(s)}
              data-testid={`system-${s}`}
            >
              {s === "parkpilot" ? "ParkPilot" : "Baseline"}
            </button>
          ))}
        </div>
        <label>
          seed
          <input
            type="number"
            min={0}
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value))}
            style={{ width: "4em" }}
          />
        </label>
        <select
          value={rig}
          onChange={(e) => setRig(e.target.value as Rig)}
          aria-label="camera rig"
          data-testid="rig"
        >
          {RIGS.map((r) => (
            <option key={r.id} value={r.id}>
              {r.label}
            </option>
          ))}
        </select>
        {current?.cold_start && (
          <label title="Sentry-style change detection while parked">
            <input
              type="checkbox"
              checked={sentry}
              onChange={(e) => setSentry(e.target.checked)}
              data-testid="sentry"
            />
            sentry
          </label>
        )}
        <button
          type="button"
          className="primary"
          onClick={start}
          disabled={!scenario}
          data-testid="start"
        >
          Start
        </button>
      </div>
      {current && <p className="muted">{current.description}</p>}
      {error && <p className="error">{error}</p>}
    </section>
  );
}
