import { useState } from "react"
import { useDropzone } from "react-dropzone"
import { Check, Upload, X } from "lucide-react"
import { documentLabels } from "@/lib/claimLabels"

export interface ClaimAttachment {
  id: string
  file: File
  type: string
  uploaded?: boolean
}

interface ImageUploadProps {
  files: ClaimAttachment[]
  onChange: (files: ClaimAttachment[]) => void
  disabled?: boolean
}

export default function ImageUpload({ files, onChange, disabled }: ImageUploadProps) {
  const [error, setError] = useState("")
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    disabled,
    onDrop(accepted, rejected) {
      if (accepted.length) {
        onChange([...files, ...accepted.map((file) => ({ id: crypto.randomUUID(), file, type: "" }))])
      }
      setError(rejected.map(({ file, errors }) => `${file.name}: ${errors[0].message}`).join(" "))
    },
    accept: { "image/*": [".jpg", ".jpeg", ".png", ".gif"], "application/pdf": [".pdf"] },
    maxSize: 10 * 1024 * 1024,
  })

  return (
    <div>
      <div {...getRootProps({
        className: `flex flex-col items-center justify-center rounded-lg border-2 border-dashed p-5 text-center ${disabled ? "opacity-50" : "cursor-pointer hover:border-primary-light"} ${isDragActive ? "border-primary-light bg-background" : "border-border"}`,
        "aria-label": "Add supporting attachments",
      })}>
        <input {...getInputProps()} />
        <Upload size={21} className="mb-2 text-primary-light" aria-hidden="true" />
        <p className="text-sm font-semibold">Add attachments</p>
        <p className="mt-1 text-xs text-text-secondary">Images or PDF, up to 10 MB each</p>
      </div>
      {error && <p role="alert" className="mt-2 text-sm text-negative">{error}</p>}

      {files.length > 0 && (
        <ul className="mt-3 divide-y divide-border rounded-md border border-border">
          {files.map((attachment) => (
            <li key={attachment.id} className="flex flex-wrap items-center gap-2 p-3">
              <span className="min-w-0 flex-1 break-all text-sm font-medium">{attachment.file.name}</span>
              {attachment.uploaded ? (
                <span className="inline-flex items-center gap-1 text-xs text-positive"><Check size={15} /> Saved</span>
              ) : (
                <>
                  <select aria-label={`Document type for ${attachment.file.name}`} value={attachment.type} disabled={disabled}
                    className="min-w-0 rounded-md border border-border px-2 py-1.5 text-sm"
                    onChange={(event) => onChange(files.map((item) => item.id === attachment.id ? { ...item, type: event.target.value } : item))}>
                    <option value="">Select type</option>
                    {Object.entries(documentLabels).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
                  </select>
                  <button type="button" aria-label={`Remove ${attachment.file.name}`} disabled={disabled}
                    className="rounded p-1.5 text-text-secondary hover:bg-background hover:text-negative"
                    onClick={() => onChange(files.filter((item) => item.id !== attachment.id))}>
                    <X size={16} />
                  </button>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
