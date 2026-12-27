export type Level = "ok" | "warn" | "late";

export type Dish = {
  id: number;
  label: string | null;
  level: Level;
  wait_s: number;
  hidden: boolean;
  box: [number, number, number, number];
};

export type Board = { at: number; warn_s: number; late_s: number; dishes: Dish[] };

export type Stats = {
  picked_up: number;
  average_wait_s: number | null;
  median_wait_s: number | null;
  longest_wait_s: number | null;
  late: number;
  by_dish: { label: string; picked_up: number; average_wait_s: number }[];
};

export type Finished = {
  run_id: string;
  dish_id: number;
  label: string | null;
  placed_at: number;
  wait_s: number;
  level: Level;
};

export const API = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
export const WS = API.replace(/^http/, "ws") + "/ws";

export async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(API + path, { signal, cache: "no-store" });
  if (!response.ok) throw new Error(`${path} answered ${response.status}`);
  return response.json() as Promise<T>;
}

export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export function dishName(label: string | null): string {
  if (!label || label === "unnamed") return "Unnamed dish";
  const words = label.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}
