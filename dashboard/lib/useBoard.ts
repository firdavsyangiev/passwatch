"use client";

import { useEffect, useRef, useState } from "react";
import { WS, type Board } from "./api";

type Message = { type: "board"; age_s: number | null; board: Board | null } | { type: "history_changed" };

/** No update for this long means the camera stopped, even if the socket is still open. */
const STALE_AFTER_S = 5;

export function useBoard() {
  const [board, setBoard] = useState<Board | null>(null);
  const [connected, setConnected] = useState(false);
  const [silentFor, setSilentFor] = useState(0);
  const [historyVersion, setHistoryVersion] = useState(0);
  const updatedAt = useRef<number | null>(null);

  useEffect(() => {
    let socket: WebSocket | undefined;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let attempts = 0;
    let closed = false;

    const connect = () => {
      socket = new WebSocket(WS);
      socket.onopen = () => {
        attempts = 0;
        setConnected(true);
        setHistoryVersion((v) => v + 1);
      };
      socket.onmessage = (event) => {
        const message = JSON.parse(event.data) as Message;
        if (message.type === "history_changed") {
          setHistoryVersion((v) => v + 1);
          return;
        }
        if (message.board) {
          setBoard(message.board);
          updatedAt.current = Date.now() - (message.age_s ?? 0) * 1000;
        }
      };
      socket.onclose = () => {
        setConnected(false);
        if (!closed) retry = setTimeout(connect, Math.min(10_000, 500 * 2 ** attempts++));
      };
    };
    connect();

    const tick = setInterval(() => {
      if (updatedAt.current !== null) setSilentFor((Date.now() - updatedAt.current) / 1000);
    }, 1000);

    return () => {
      closed = true;
      clearTimeout(retry);
      clearInterval(tick);
      socket?.close();
    };
  }, []);

  return { board, connected, silentFor, stale: silentFor > STALE_AFTER_S, historyVersion };
}
