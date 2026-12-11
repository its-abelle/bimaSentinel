import type { ClaimSummary } from "@/types/claim"
import { Link } from "react-router-dom"
import { ArrowUpRight } from "lucide-react"
import { claimDate, decisionLabels, recommendationLabels, statusLabels } from "@/lib/claimLabels"
import RiskBadge from "./RiskBadge"

export default function ClaimsTable({ claims }: { claims: ClaimSummary[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[690px] text-left text-sm">
        <thead className="bg-background text-xs font-semibold text-text-secondary">
          <tr>
            <th scope="col" className="px-5 py-3.5">Vehicle / Claimant</th>
            <th scope="col" className="px-4 py-3.5">Workflow</th>
            <th scope="col" className="px-4 py-3.5">Risk</th>
            <th scope="col" className="px-4 py-3.5">Recommendation / Decision</th>
            <th scope="col" className="px-4 py-3.5">Received</th>
            <th scope="col" className="pr-5"><span className="sr-only">Open claim</span></th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {claims.map((claim) => (
            <tr key={claim.id} className="transition-colors hover:bg-background/60">
              <th scope="row" className="px-5 py-4">
                <div className="font-mono text-sm font-semibold text-text">{claim.vehicle_registration}</div>
                <div className="mt-1 font-normal text-text-secondary">{claim.customer_name || "Unnamed claimant"}</div>
              </th>
              <td className="px-4 py-4">
                <span className={claim.status === "failed" ? "font-medium text-negative" : "text-text-secondary"}>
                  {statusLabels[claim.status] || claim.status}
                </span>
              </td>
              <td className="px-4 py-4">
                {claim.overall_risk_level && ["completed", "decision_pending", "finalized"].includes(claim.status)
                  ? <RiskBadge level={claim.overall_risk_level} score={claim.overall_risk_score} />
                  : <span className="text-muted">—</span>}
              </td>
              <td className="px-4 py-4">
                {(claim.human_decision ? decisionLabels[claim.human_decision] : recommendationLabels[claim.final_recommendation]) || "—"}
              </td>
              <td className="whitespace-nowrap px-4 py-4 text-xs text-text-secondary">{claimDate(claim.created_at)}</td>
              <td className="py-4 pr-5 text-right">
                <Link to={`/claims/${claim.id}`} aria-label={`Open claim for ${claim.vehicle_registration}`}
                  className="inline-flex items-center gap-1 rounded-md px-2 py-1.5 text-sm font-semibold text-primary-light hover:bg-background">
                  Open <ArrowUpRight size={14} aria-hidden="true" />
                </Link>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
