import { useEffect, useState } from "react";
import { saraApi } from "../api/client";
import { useEditorStore } from "../store/useEditorStore";
import { CloseIcon, CopyIcon, DownloadIcon } from "./Icons";

type ExportTab = "python" | "cpp" | "json";

/** Floating modal generating ready-to-paste Python / C++ Named Command stubs or Mission JSON. */
export function CodeExportModal() {
  const open = useEditorStore((s) => s.codeModalOpen);
  const setOpen = useEditorStore((s) => s.setCodeModalOpen);
  const mission = useEditorStore((s) => s.mission);

  const [tab, setTab] = useState<ExportTab>("python");
  const [code, setCode] = useState("");
  const [filename, setFilename] = useState("mission_commands.py");
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!open || !mission) return;
    setCopied(false);
    if (tab === "json") {
      setFilename(`${mission.mission_id}.json`);
      setCode(JSON.stringify(mission, null, 2));
      setLoading(false);
      return;
    }
    let cancelled = false;
    setLoading(true);
    saraApi
      .generateCommandCode(mission, tab)
      .then((res) => {
        if (cancelled) return;
        setFilename(res.filename);
        setCode(res.code);
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setCode(`// Failed to generate code: ${err instanceof Error ? err.message : String(err)}`);
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, mission, tab]);

  if (!open || !mission) return null;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored if clipboard blocked
    }
  };

  const handleDownload = () => {
    const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="modal-backdrop" onClick={() => setOpen(false)}>
      <div className="analytics-modal glass" style={{ width: "min(760px, 100%)" }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <span className="brand-title" style={{ fontSize: 15 }}>
              Export Marker Command Code
            </span>
            <div className="segmented">
              <button className={tab === "python" ? "seg-btn active" : "seg-btn"} onClick={() => setTab("python")}>
                Python
              </button>
              <button className={tab === "cpp" ? "seg-btn active" : "seg-btn"} onClick={() => setTab("cpp")}>
                C++ / MCU
              </button>
              <button className={tab === "json" ? "seg-btn active" : "seg-btn"} onClick={() => setTab("json")}>
                Mission JSON
              </button>
            </div>
          </div>
          <button className="icon-btn" title="Close" onClick={() => setOpen(false)}>
            <CloseIcon />
          </button>
        </div>

        <div className="modal-body">
          <div className="analytics-toolbar">
            <span style={{ color: "var(--text-soft)", fontSize: 12 }}>
              {tab === "python"
                ? "Drop this file into your Python robot repo — every custom marker fires its decorated @named_commands.command(...) function."
                : tab === "cpp"
                  ? "Drop this header into your onboard C++/Arduino/ROS2 project and fill in each command lambda."
                  : "Complete self-contained NED mission JSON including all 3D waypoints, custom markers, and parameters."}
            </span>
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn-soft" onClick={() => void handleCopy()}>
                <CopyIcon /> {copied ? "Copied!" : "Copy"}
              </button>
              <button className="btn-run" onClick={handleDownload}>
                <DownloadIcon size={13} /> {filename}
              </button>
            </div>
          </div>

          <pre className="code-block">{loading ? "Generating handler stubs..." : code}</pre>
        </div>
      </div>
    </div>
  );
}
