import { Navigate, Outlet, useLocation } from "react-router-dom"
import { Loader2 } from "lucide-react"
import { useAuth } from "@/hooks/useAuth"

export default function RequireAuth() {
  const { officer } = useAuth()
  const location = useLocation()

  if (officer === undefined) {
    return (
      <div className="flex min-h-screen items-center justify-center text-sm text-text-secondary">
        <Loader2 size={18} className="mr-2 animate-spin" aria-hidden="true" /> Checking your session…
      </div>
    )
  }
  if (officer === null) {
    return <Navigate to="/login" replace state={{ from: location.pathname + location.search }} />
  }
  return <Outlet />
}
