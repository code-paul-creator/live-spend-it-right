export function formatINR(amount: number): string {
  const rounded = Math.round(amount || 0);
  return "₹" + rounded.toLocaleString("en-IN");
}

export function formatINRShort(amount: number): string {
  const abs = Math.abs(amount || 0);
  const sign = amount < 0 ? "-" : "";
  if (abs >= 10_000_000) return `${sign}₹${(abs / 10_000_000).toFixed(2)} Cr`;
  if (abs >= 100_000) return `${sign}₹${(abs / 100_000).toFixed(2)} L`;
  if (abs >= 1_000) return `${sign}₹${(abs / 1_000).toFixed(1)}k`;
  return `${sign}₹${Math.round(abs)}`;
}

export function formatCompact(n: number): string {
  const abs = Math.abs(n || 0);
  const sign = n < 0 ? "-" : "";
  if (abs >= 1_000_000) return `${sign}${(abs / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `${sign}${(abs / 1_000).toFixed(1)}k`;
  return `${sign}${Math.round(abs)}`;
}

export function formatPct(val: number, decimals = 2): string {
  return `${(val * 100).toFixed(decimals)}%`;
}

export function trustBadgeClass(trust: string): string {
  switch (trust) {
    case "Reliable":
      return "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25";
    case "Review Suggested":
      return "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25";
    case "High Risk":
      return "bg-rose-500/10 text-rose-700 dark:text-rose-300 border-rose-500/25";
    default:
      return "bg-slate-500/10 text-slate-700 dark:text-slate-300 border-slate-500/25";
  }
}

export function trendBadgeClass(direction: string): string {
  switch (direction) {
    case "Rising":
      return "bg-teal-500/10 text-teal-700 dark:text-teal-300 border-teal-500/25";
    case "Declining":
    case "Saturated":
      return "bg-rose-500/10 text-rose-700 dark:text-rose-300 border-rose-500/25";
    default:
      return "bg-sky-500/10 text-sky-700 dark:text-sky-300 border-sky-500/25";
  }
}
