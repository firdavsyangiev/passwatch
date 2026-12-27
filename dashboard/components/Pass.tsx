import type { Board, Level } from "@/lib/api";
import { clock, dishName } from "@/lib/api";
import styles from "./Pass.module.css";

const STATUS: Record<Level, string> = { ok: "Fresh", warn: "Take soon", late: "Take now" };

function StatusIcon({ level }: { level: Level }) {
  return (
    <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" className={styles[level]}>
      {level === "ok" && <circle cx="8" cy="8" r="6.5" fill="var(--c)" />}
      {level === "warn" && <path d="M8 1.2 15 14H1Z" fill="var(--c)" />}
      {level === "late" && <path d="M5 1h6l4 4v6l-4 4H5l-4-4V5Z" fill="var(--c)" />}
    </svg>
  );
}

export function Pass({ board, frozen }: { board: Board; frozen: boolean }) {
  // The axis ends a little after "late", so a late dish visibly runs past the line.
  const longest = board.dishes[0]?.wait_s ?? 0;
  const end = Math.max(board.late_s * 1.25, longest * 1.05);
  const at = (seconds: number) => `${(Math.min(seconds, end) / end) * 100}%`;

  if (board.dishes.length === 0) {
    return <p className={styles.empty}>The pass is clear. A dish appears here as soon as it is put down.</p>;
  }

  return (
    <div className={styles.pass} data-frozen={frozen} style={{ "--warn-at": at(board.warn_s), "--late-at": at(board.late_s) } as React.CSSProperties}>
      <div className={styles.axis} aria-hidden="true">
        <div>
          <span style={{ left: at(board.warn_s) }}>{clock(board.warn_s)}</span>
          <span style={{ left: at(board.late_s) }}>{clock(board.late_s)} late</span>
        </div>
      </div>
      <ol className={styles.rows}>
        {board.dishes.map((dish) => (
          <li key={dish.id} className={`${styles.row} ${styles[dish.level]}`}>
            <div className={styles.name}>
              <strong>{dishName(dish.label)}</strong>
              <span>
                <StatusIcon level={dish.level} />
                {STATUS[dish.level]}
                {dish.hidden && !frozen ? ", out of sight" : ""}
              </span>
            </div>
            <div className={styles.track} aria-hidden="true">
              <div className={styles.bar} style={{ width: at(dish.wait_s) }} />
            </div>
            <time className={styles.clock}>{clock(dish.wait_s)}</time>
          </li>
        ))}
      </ol>
    </div>
  );
}
