import { useEffect, useState } from "react"
import type { SSEEvent } from "@/types/claim"

export function useSSE(url: string | null, connection: number) {
  const [nodes, setNodes] = useState<Record<string, "running" | "complete">>({})
  const [outcome, setOutcome] = useState<"complete" | "failed" | "stopped" | "disconnected" | null>(null)
  const [stopMessage, setStopMessage] = useState("")

  useEffect(() => {
    setNodes({})
    setOutcome(null)
    if (!url) return
    setStopMessage("")

    const stream = new EventSource(url)
    stream.onmessage = ({ data }) => {
      const message: SSEEvent = JSON.parse(data)
      if (message.event === "node_start" || message.event === "node_end") {
        const name = message.data.node
        if (typeof name === "string") {
          const status = message.event === "node_start" ? "running" : "complete"
          setNodes((previous) => ({ ...previous, [name]: status }))
        }
      } else if (message.event === "complete" || message.event === "error" || message.event === "stopped") {
        if (message.event === "stopped" && typeof message.data.message === "string") {
          setStopMessage(message.data.message)
        }
        setOutcome(message.event === "error" ? "failed" : message.event)
        stream.close()
      }
    }
    stream.onerror = () => {
      setOutcome("disconnected")
      stream.close()
    }
    return () => stream.close()
  }, [url, connection])

  return { nodes, outcome, stopMessage }
}
