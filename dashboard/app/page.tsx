"use client";

import { Pass } from "@/components/Pass";
import { Service } from "@/components/Service";
import { useBoard } from "@/lib/useBoard";

export default function Page() {
  const { board, connected, silentFor, stale, historyVersion } = useBoard();
  const live = connected && board !== null && !stale;
  const count = board?.dishes.length ?? 0;

  return (
    <main>
      <header className="top">
        <h1>{live && count > 0 ? `${count} ${count === 1 ? "dish" : "dishes"} waiting` : "The pass"}</h1>
        <p className="signal" data-live={live} role="status">
          {live ? "Camera is live" : connected ? "No camera signal" : "Connecting to the API"}
        </p>
      </header>
      {board && !live && (
        <p className="warning" role="alert">
          Nothing received for {Math.round(silentFor)} seconds. The clocks below have stopped, so check the pass yourself.
        </p>
      )}
      {board ? (
        <Pass board={board} frozen={!live} />
      ) : (
        <p>Start the camera with “passwatch run”, or “passwatch demo” to try it with simulated dishes.</p>
      )}
      <Service version={historyVersion} />
    </main>
  );
}
