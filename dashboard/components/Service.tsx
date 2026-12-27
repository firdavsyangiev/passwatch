"use client";

import { useEffect, useState } from "react";
import { clock, dishName, get, type Finished, type Stats } from "@/lib/api";
import styles from "./Service.module.css";

const RANGES = [
  { hours: 1, label: "Last hour" },
  { hours: 12, label: "Last 12 hours" },
  { hours: 168, label: "Last 7 days" },
];

export function Service({ version }: { version: number }) {
  const [hours, setHours] = useState(12);
  const [data, setData] = useState<{ stats: Stats; history: Finished[] } | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const abort = new AbortController();
    Promise.all([
      get<Stats>(`/api/stats?hours=${hours}`, abort.signal),
      get<Finished[]>(`/api/history?hours=${hours}&limit=12`, abort.signal),
    ])
      .then(([stats, history]) => {
        setData({ stats, history });
        setFailed(false);
      })
      .catch((e: unknown) => {
        if (!(e instanceof DOMException && e.name === "AbortError")) setFailed(true);
      });
    return () => abort.abort();
  }, [hours, version]);

  return (
    <section aria-labelledby="service">
      <header className={styles.head}>
        <h2 id="service">Picked up</h2>
        <div role="group" aria-label="Period" className={styles.ranges}>
          {RANGES.map((r) => (
            <button key={r.hours} type="button" aria-pressed={r.hours === hours} onClick={() => setHours(r.hours)}>
              {r.label}
            </button>
          ))}
        </div>
      </header>
      {failed && <p className={styles.note}>The numbers could not be loaded. Check that the API is running.</p>}
      {data && data.stats.picked_up === 0 && !failed && <p className={styles.note}>Nothing has been picked up in this period.</p>}
      {data && data.stats.picked_up > 0 && <Numbers {...data} />}
    </section>
  );
}

function Numbers({ stats, history }: { stats: Stats; history: Finished[] }) {
  const longest = Math.max(...stats.by_dish.map((d) => d.average_wait_s));
  return (
    <>
      <dl className={styles.stats}>
        <div>
          <dt>Dishes</dt>
          <dd>{stats.picked_up}</dd>
        </div>
        <div>
          <dt>Average wait</dt>
          <dd>{clock(stats.average_wait_s ?? 0)}</dd>
        </div>
        <div>
          <dt>Longest wait</dt>
          <dd>{clock(stats.longest_wait_s ?? 0)}</dd>
        </div>
        <div>
          <dt>Taken late</dt>
          <dd>
            {stats.late} <small>of {stats.picked_up}</small>
          </dd>
        </div>
      </dl>
      <div className={styles.columns}>
        <figure className={styles.chart}>
          <figcaption>Average wait by dish</figcaption>
          <ul>
            {stats.by_dish.map((d) => (
              <li key={d.label} tabIndex={0} aria-label={`${dishName(d.label)}: ${clock(d.average_wait_s)} on average, ${d.picked_up} picked up`}>
                <span>{dishName(d.label)}</span>
                <div>
                  <i style={{ width: `${(d.average_wait_s / longest) * 100}%` }} />
                  <b>{clock(d.average_wait_s)}</b>
                </div>
                <em role="tooltip">{d.picked_up} picked up</em>
              </li>
            ))}
          </ul>
        </figure>
        <table className={styles.table}>
          <caption>Most recent</caption>
          <thead>
            <tr>
              <th scope="col">Dish</th>
              <th scope="col">Taken at</th>
              <th scope="col">Waited</th>
            </tr>
          </thead>
          <tbody>
            {history.map((h) => (
              <tr key={`${h.run_id}-${h.dish_id}`}>
                <td>{dishName(h.label)}</td>
                <td>{new Date((h.placed_at + h.wait_s) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</td>
                <td>
                  {clock(h.wait_s)}
                  {h.level === "late" && <span className={styles.late}>late</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
