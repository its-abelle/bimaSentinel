import { Outlet } from "react-router-dom"
import Header from "./Header"

export default function Layout() {
  return (
    <div className="min-h-screen bg-background">
      <Header />
      <main className="mx-auto max-w-7xl px-4 py-7 sm:px-8 sm:py-9">
        <Outlet />
      </main>
    </div>
  )
}
