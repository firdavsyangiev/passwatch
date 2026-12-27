import "@fontsource-variable/archivo/standard.css";
import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "PassWatch",
  description: "How long each finished dish has been waiting at the pass",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
