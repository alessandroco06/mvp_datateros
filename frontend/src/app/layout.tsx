import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "CRED | Datateros — Data League 2026",
  description: "Plataforma de Retención Preventiva con Risk Gate SBS y Analista Virtual",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="es" className="dark">
      <body>
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
