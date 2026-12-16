import { createContext, useContext } from "react"
import type { Officer } from "@/types/claim"

export interface AuthState {
  /** undefined while the session is being checked, null when signed out. */
  officer: Officer | null | undefined
  signIn: (username: string, password: string) => Promise<void>
  signOut: () => Promise<void>
}

export const AuthContext = createContext<AuthState | null>(null)

export function useAuth(): AuthState {
  const auth = useContext(AuthContext)
  if (!auth) throw new Error("useAuth must be used inside AuthProvider")
  return auth
}
