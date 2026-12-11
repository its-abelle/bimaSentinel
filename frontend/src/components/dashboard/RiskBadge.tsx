import { cn } from "@/lib/utils"

interface RiskBadgeProps {
  level: string
  score: number
}

export default function RiskBadge({ level, score }: RiskBadgeProps) {
  const colors: Record<string, string> = {
    LOW: "bg-positive/10 text-positive border-positive/20",
    MEDIUM: "bg-warning/10 text-warning border-warning/20",
    HIGH: "bg-orange-100 text-orange-700 border-orange-300",
    CRITICAL: "bg-negative/10 text-negative border-negative/20",
  }

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider",
        colors[level] || "bg-border/40 text-muted",
      )}
    >
      <span
        className={cn(
          "h-1.5 w-1.5 rounded-full",
          level === "LOW" && "bg-positive",
          level === "MEDIUM" && "bg-warning",
          level === "HIGH" && "bg-orange-500",
          level === "CRITICAL" && "bg-negative",
        )}
      />
      {colors[level] ? <>{level} · {score}</> : "Unrated"}
    </span>
  )
}
