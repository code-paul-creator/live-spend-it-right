import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Spend It Right — AI Influencer Campaign Co-Pilot",
  description:
    "AI-native influencer spending platform powered by trained ML prediction models, three specialist agents, and explainable MILP budget optimization.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="font-sans min-h-screen antialiased">{children}</body>
    </html>
  );
}
