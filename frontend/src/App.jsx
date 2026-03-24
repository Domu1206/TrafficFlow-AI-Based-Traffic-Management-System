import { useEffect, useRef, useState } from "react";

function ProgressBar({ label, value }) {
  const pct = Math.max(0, Math.min(100, Number(value || 0)));
  return (
    <div className="progress-group">
      <div className="progress-label-row">
        <span>{label}</span>
        <span>{pct.toFixed(1)}%</span>
      </div>
      <div className="progress-track">
        <div className="progress-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function AppHeader({ activeView, onGoInput, onGoDashboard, onGoHistory, canOpenDashboard, busy }) {
  return (
    <header className="app-header">
      <div className="header-inner">
        <div className="header-brand">TrafficFlow</div>
        <nav className="header-nav">
          <button
            type="button"
            className={`nav-btn ${activeView === "input" ? "active" : ""}`}
            onClick={onGoInput}
            disabled={busy}
          >
            Input
          </button>
          <button
            type="button"
            className={`nav-btn ${activeView === "dashboard" ? "active" : ""}`}
            onClick={onGoDashboard}
            disabled={busy || !canOpenDashboard}
          >
            Last Run
          </button>
          <button
            type="button"
            className={`nav-btn ${activeView === "history" ? "active" : ""}`}
            onClick={onGoHistory}
            disabled={busy}
          >
            History
          </button>
        </nav>
      </div>
    </header>
  );
}

function Dashboard({ data }) {
  const rows = Array.isArray(data?.violations) ? data.violations : [];
  const [zoomImage, setZoomImage] = useState(null);

  useEffect(() => {
    if (!zoomImage) {
      return undefined;
    }
    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        setZoomImage(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [zoomImage]);

  return (
    <main className="dash-bg">
      <section className="dash-wrap">
        <header className="dash-header">
          <h1 className="dash-title">{data?.title || "Traffic Monitoring Dashboard"}</h1>
          {data?.info_text ? <p className="dash-info">{data.info_text}</p> : null}
        </header>

        {data?.output_video_name ? (
          <section className="video-panel">
            <video key={data.output_video_name} controls preload="metadata">
              <source src={`/outputs/${encodeURIComponent(data.output_video_name)}`} type="video/mp4" />
            </video>
          </section>
        ) : null}

        <section className="table-panel">
          <table className="traffic-table">
            <thead>
              <tr>
                <th>Violation Type</th>
                <th>Speed</th>
                <th>Plate</th>
                <th>Time</th>
                <th>Evidence</th>
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr>
                  <td colSpan={5} className="no-data">
                    No violations found.
                  </td>
                </tr>
              ) : (
                rows.map((row, idx) => (
                  <tr key={`${row.timestamp}-${row.plate_number}-${idx}`}>
                    <td>{row.violation_type}</td>
                    <td>{row.speed_text}</td>
                    <td>
                      <span className="plate-chip">{row.plate_number}</span>
                    </td>
                    <td>{row.timestamp}</td>
                    <td>
                      {row.has_evidence && row.snapshot_name ? (
                        <img
                          className="evidence-img evidence-clickable"
                          src={`/evidence/${encodeURIComponent(row.snapshot_name)}`}
                          alt="evidence"
                          onClick={() =>
                            setZoomImage({
                              src: `/evidence/${encodeURIComponent(row.snapshot_name)}`,
                              alt: `${row.violation_type} evidence`
                            })
                          }
                        />
                      ) : (
                        <span className="muted">Evidence Not Available</span>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </section>
      </section>

      {zoomImage ? (
        <div className="lightbox-backdrop" onClick={() => setZoomImage(null)}>
          <div className="lightbox-content" onClick={(event) => event.stopPropagation()}>
            <button type="button" className="lightbox-close" onClick={() => setZoomImage(null)}>
              x
            </button>
            <img src={zoomImage.src} alt={zoomImage.alt} className="lightbox-image" />
          </div>
        </div>
      ) : null}
    </main>
  );
}

function InputPanel({
  file,
  onFileChange,
  onUpload,
  onLive,
  busy,
  uploadProgress,
  processingProgress,
  statusText,
  errorText
}) {
  return (
    <main className="landing-bg">
      <section className="center-wrap">
        <div className="entry-card">
          <h1 className="entry-title">Traffic Monitoring System</h1>
          <p className="entry-subtitle">Select the input source to begin analysis</p>

          {errorText ? <p className="error-text">{errorText}</p> : null}

          <div className="upload-form">
            <input
              id="videoInput"
              type="file"
              accept="video/*,image/*,.mkv,.avi,.mov,.mp4,.webm,.flv,.wmv,.ts,.m2ts,.3gp,.mpeg,.mpg,.m4v,.vob,.asf,.ogv,.mxf,.jpg,.jpeg,.png,.bmp,.webp,.tif,.tiff"
              onChange={onFileChange}
              disabled={busy}
            />
            <button type="button" className="btn btn-upload" onClick={onUpload} disabled={busy}>
              Upload Traffic Video/Image
            </button>
          </div>

          <p className="or-label">OR</p>
          <button type="button" className="btn btn-live" onClick={onLive} disabled={busy}>
            Live Camera
          </button>

          {busy ? (
            <section className="progress-panel">
              <p className="progress-status">{statusText || "Starting..."}</p>
              {file ? <ProgressBar label="Upload" value={uploadProgress} /> : null}
              <ProgressBar label="Processing" value={processingProgress} />
            </section>
          ) : null}
        </div>
      </section>
    </main>
  );
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [processingProgress, setProcessingProgress] = useState(0);
  const [statusText, setStatusText] = useState("");
  const [errorText, setErrorText] = useState("");
  const [view, setView] = useState("input");
  const [dashboardData, setDashboardData] = useState(null);
  const [lastRunId, setLastRunId] = useState(null);
  const pollTimerRef = useRef(null);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current) {
        clearInterval(pollTimerRef.current);
      }
    };
  }, []);

  const resetProgress = () => {
    setUploadProgress(0);
    setProcessingProgress(0);
    setStatusText("");
    setErrorText("");
  };

  const loadRun = async (runId) => {
    const res = await fetch(`/api/run/${runId}`);
    const data = await res.json();
    if (!data.ok) {
      throw new Error(data.error || "Failed to load run details");
    }
    setDashboardData(data);
    setLastRunId(runId);
    setView("dashboard");
  };

  const loadHistory = async () => {
    try {
      const res = await fetch("/api/history?limit=100");
      const data = await res.json();
      if (!data.ok) {
        throw new Error(data.error || "Failed to load history");
      }
      setDashboardData(data);
      setView("history");
      setErrorText("");
    } catch (err) {
      setErrorText(err.message || "Failed to load MongoDB history.");
    }
  };

  const pollJob = (jobId) => {
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
    }

    pollTimerRef.current = setInterval(async () => {
      try {
        const res = await fetch(`/api/status/${jobId}`);
        const data = await res.json();
        if (!data.ok) {
          throw new Error(data.error || "Failed to fetch job status");
        }

        setProcessingProgress(data.progress || 0);
        setStatusText(data.message || "Processing...");

        if (data.status === "done") {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
          await loadRun(data.run_id);
          setBusy(false);
          setSelectedFile(null);
        }

        if (data.status === "error") {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
          setBusy(false);
          setErrorText(data.error || "Processing failed.");
        }
      } catch (err) {
        clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
        setBusy(false);
        setErrorText(err.message || "Network error while checking progress.");
      }
    }, 700);
  };

  const startUpload = async () => {
    if (!selectedFile) {
      setErrorText("Select a traffic video or image first.");
      return;
    }
    setBusy(true);
    resetProgress();
    setStatusText("Uploading file...");

    try {
      const formData = new FormData();
      formData.append("video", selectedFile);
      const data = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", "/api/start-upload", true);
        xhr.responseType = "json";

        xhr.upload.onprogress = (event) => {
          if (!event.lengthComputable) {
            return;
          }
          const pct = (event.loaded / event.total) * 100;
          setUploadProgress(pct);
          setStatusText(`Uploading file... ${pct.toFixed(1)}%`);
        };

        xhr.onload = () => {
          let payload = xhr.response;
          if (!payload) {
            try {
              payload = JSON.parse(xhr.responseText || "{}");
            } catch (error) {
              payload = { ok: false, error: "Invalid server response." };
            }
          }
          if (xhr.status >= 200 && xhr.status < 300 && payload.ok) {
            resolve(payload);
          } else {
            reject(new Error(payload.error || "Failed to start upload processing."));
          }
        };

        xhr.onerror = () => reject(new Error("Network error while uploading video."));
        xhr.send(formData);
      });

      setUploadProgress(100);
      setStatusText("Upload complete. Processing...");
      pollJob(data.job_id);
    } catch (err) {
      setBusy(false);
      setErrorText(err.message || "Failed to upload and process video.");
    }
  };

  const startLive = async () => {
    setBusy(true);
    setSelectedFile(null);
    resetProgress();
    setStatusText("Starting live camera...");
    try {
      const res = await fetch("/api/start-live", { method: "POST" });
      const data = await res.json();
      if (!data.ok) {
        throw new Error(data.error || "Failed to start live processing.");
      }
      pollJob(data.job_id);
    } catch (err) {
      setBusy(false);
      setErrorText(err.message || "Failed to start live camera processing.");
    }
  };

  const goToInput = () => {
    setView("input");
    setErrorText("");
  };

  const goToLastRun = async () => {
    if (!lastRunId) {
      return;
    }
    try {
      await loadRun(lastRunId);
    } catch (err) {
      setErrorText(err.message || "Failed to load last run.");
      setView("input");
    }
  };

  if (view === "dashboard" || view === "history") {
    return (
      <>
        <AppHeader
          activeView={view}
          onGoInput={goToInput}
          onGoDashboard={goToLastRun}
          onGoHistory={loadHistory}
          canOpenDashboard={Boolean(lastRunId)}
          busy={busy}
        />
        <Dashboard data={dashboardData} />
      </>
    );
  }

  return (
    <>
      <AppHeader
        activeView="input"
        onGoInput={goToInput}
        onGoDashboard={goToLastRun}
        onGoHistory={loadHistory}
        canOpenDashboard={Boolean(lastRunId)}
        busy={busy}
      />
      <InputPanel
        file={selectedFile}
        onFileChange={(event) => {
          const file = event.target.files && event.target.files[0] ? event.target.files[0] : null;
          setSelectedFile(file);
          setErrorText("");
        }}
        onUpload={startUpload}
        onLive={startLive}
        busy={busy}
        uploadProgress={uploadProgress}
        processingProgress={processingProgress}
        statusText={statusText}
        errorText={errorText}
      />
    </>
  );
}
