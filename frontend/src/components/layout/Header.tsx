import { Link, useLocation } from "react-router-dom"
import { Shield, FileText, LayoutDashboard, LogOut } from "lucide-react"
import { useAuth } from "@/hooks/useAuth"

const navLinks = [
  { to: "/dashboard", label: "Claims queue", icon: LayoutDashboard },
  { to: "/", label: "New claim", icon: FileText },
]

export default function Header() {
  const location = useLocation()
  const { officer, signOut } = useAuth()

  return (
    <header className="border-b border-border bg-surface">
      <div className="mx-auto flex min-h-16 max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-2 sm:px-8">
        <Link to="/dashboard" className="flex items-center gap-2.5 rounded no-underline">
          <span className="rounded-lg bg-primary p-2 text-white"><Shield size={18} aria-hidden="true" /></span>
          <span className="font-display text-xl font-semibold text-primary tracking-tight">
            BimaSentinel
          </span>
        </Link>

        <nav aria-label="Main navigation" className="flex items-center gap-1">
          {navLinks.map((link) => {
            const Icon = link.icon
            const current = location.pathname === link.to
            const active = current || (link.to === "/dashboard" && location.pathname.startsWith("/claims/"))
            return (
              <Link
                key={link.to}
                to={link.to}
                aria-current={current ? "page" : undefined}
                className={`flex items-center gap-1.5 rounded-md px-3 py-2 text-sm font-medium no-underline transition-colors ${
                  active
                    ? "bg-background text-primary-light"
                    : "text-text-secondary hover:bg-border/40 hover:text-text"
                }`}
              >
                <Icon size={16} aria-hidden="true" />
                {link.label}
              </Link>
            )
          })}
          {officer && (
            <span className="ml-2 flex items-center gap-1 border-l border-border pl-3 text-sm text-text-secondary">
              <span title={officer.username}>{officer.display_name}</span>
              <button type="button" onClick={() => { void signOut() }}
                className="flex items-center gap-1.5 rounded-md px-3 py-2 font-medium hover:bg-border/40 hover:text-text">
                <LogOut size={16} aria-hidden="true" /> Sign out
              </button>
            </span>
          )}
        </nav>
      </div>
    </header>
  )
}
