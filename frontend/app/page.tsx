"use client";

import {
  ChangeEvent,
  DragEvent,
  FormEvent,
  KeyboardEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

type Clause = {
  clause_type: string;
  extracted_span: string;
  confidence: string;
};

type AnalyzeResponse = {
  document_id: string;
  clause_map: Record<string, Clause[]>;
  total_clause_types: number;
  total_extracted_spans: number;
};

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
};

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const ANALYSIS_PHASES = [
  { id: "extract", title: "Extracting text from PDF" },
  { id: "chunk", title: "Chunking document" },
  { id: "index", title: "Indexing document" },
  { id: "analyze", title: "Analyzing clauses" },
  { id: "merge", title: "Merging results" },
] as const;

type AnalysisProgress = {
  step: string;
  label: string;
  current?: number;
  total?: number;
};

function phaseIndex(step: string): number {
  return ANALYSIS_PHASES.findIndex((p) => p.id === step);
}

function isPdfFile(file: File): boolean {
  if (file.type === "application/pdf") {
    return true;
  }
  return file.name.toLowerCase().endsWith(".pdf");
}

function formatApiError(responseJson: unknown): string {
  if (!responseJson || typeof responseJson !== "object" || !("detail" in responseJson)) {
    return "Request failed. Please try again.";
  }
  const detail = (responseJson as { detail: unknown }).detail;
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail) && detail[0] && typeof detail[0] === "object" && "msg" in detail[0]) {
    return String((detail[0] as { msg: string }).msg);
  }
  return "Request failed. Please try again.";
}

export default function HomePage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState<AnalysisProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        if (!cancelled) {
          chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
        }
      });
    });
    return () => {
      cancelled = true;
    };
  }, [chatMessages, chatLoading]);

  const clauseEntries = useMemo(() => {
    if (!result) {
      return [];
    }
    return Object.entries(result.clause_map).sort(([a], [b]) => a.localeCompare(b));
  }, [result]);

  const assignPdfFile = useCallback((file: File | null) => {
    setError(null);
    setResult(null);
    setAnalysisProgress(null);
    setChatMessages([]);
    setChatInput("");
    if (!file) {
      setSelectedFile(null);
      return;
    }
    if (!isPdfFile(file)) {
      setSelectedFile(null);
      setError("Please use a PDF file.");
      return;
    }
    setSelectedFile(file);
  }, []);

  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    assignPdfFile(file);
  };

  const handleDragEnter = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (event.dataTransfer.types.includes("Files")) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = "copy";
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);

    const file = event.dataTransfer.files?.[0] ?? null;
    assignPdfFile(file);
  };

  const openFilePicker = () => {
    fileInputRef.current?.click();
  };

  const onSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError(null);
    setResult(null);
    setAnalysisProgress(null);
    setChatMessages([]);
    setChatInput("");

    if (!selectedFile) {
      setError("Drop a PDF here or choose a file.");
      return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      setIsLoading(true);
      setAnalysisProgress({ step: "start", label: "Starting analysis" });

      const response = await fetch(`${API_BASE_URL}/analyze`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const responseJson = await response.json().catch(() => ({}));
        throw new Error(formatApiError(responseJson));
      }

      const reader = response.body?.getReader();
      if (!reader) {
        throw new Error("No response body from server.");
      }

      const decoder = new TextDecoder();
      let buffer = "";
      let finalResult: AnalyzeResponse | null = null;

      const processLine = (line: string) => {
        const trimmed = line.trim();
        if (!trimmed) {
          return;
        }
        let parsed: Record<string, unknown>;
        try {
          parsed = JSON.parse(trimmed) as Record<string, unknown>;
        } catch {
          return;
        }
        if (parsed.type === "progress") {
          const label = typeof parsed.label === "string" ? parsed.label : "";
          const step = typeof parsed.step === "string" ? parsed.step : "";
          const current = typeof parsed.current === "number" ? parsed.current : undefined;
          const total = typeof parsed.total === "number" ? parsed.total : undefined;
          setAnalysisProgress({ step, label, current, total });
        } else if (parsed.type === "done") {
          const documentId = parsed.document_id;
          if (typeof documentId !== "string" || !documentId) {
            throw new Error("Analysis response missing document session.");
          }
          finalResult = {
            document_id: documentId,
            clause_map:
              parsed.clause_map && typeof parsed.clause_map === "object"
                ? (parsed.clause_map as AnalyzeResponse["clause_map"])
                : {},
            total_clause_types:
              typeof parsed.total_clause_types === "number" ? parsed.total_clause_types : 0,
            total_extracted_spans:
              typeof parsed.total_extracted_spans === "number" ? parsed.total_extracted_spans : 0,
          };
        } else if (parsed.type === "error") {
          const detail = parsed.detail;
          throw new Error(typeof detail === "string" ? detail : "Analysis failed.");
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (value) {
          buffer += decoder.decode(value, { stream: true });
        }
        const parts = buffer.split(/\r?\n/);
        buffer = parts.pop() ?? "";
        for (const line of parts) {
          processLine(line);
        }
        if (done) {
          break;
        }
      }
      if (buffer.trim()) {
        processLine(buffer);
      }

      if (!finalResult) {
        throw new Error("Analysis finished without a result. Try again.");
      }
      setResult(finalResult);
      setAnalysisProgress(null);
    } catch (uploadError) {
      const message =
        uploadError instanceof Error ? uploadError.message : "Unexpected error occurred.";
      setError(message);
      setAnalysisProgress(null);
    } finally {
      setIsLoading(false);
    }
  };

  const sendChatMessage = async () => {
    const text = chatInput.trim();
    if (!text || !result?.document_id || chatLoading) {
      return;
    }

    setChatInput("");
    setChatMessages((prev) => [...prev, { role: "user", content: text }]);
    setChatLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: result.document_id,
          message: text,
        }),
      });

      const responseJson = await response.json();

      if (!response.ok) {
        throw new Error(formatApiError(responseJson));
      }

      const answer =
        responseJson &&
        typeof responseJson === "object" &&
        "answer" in responseJson &&
        typeof (responseJson as { answer: unknown }).answer === "string"
          ? (responseJson as { answer: string }).answer
          : "No answer returned.";

      setChatMessages((prev) => [...prev, { role: "assistant", content: answer }]);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Chat request failed.";
      setChatMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Could not get a reply. ${message}` },
      ]);
    } finally {
      setChatLoading(false);
    }
  };

  const onChatKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendChatMessage();
    }
  };

  return (
    <div className="page-shell">
      <header className="site-header">
        <p className="site-eyebrow">Contract intelligence</p>
        <h1 className="site-title">LexEye</h1>
        <p className="site-lede">
          Upload a contract PDF. LexEye extracts clause types and text spans using your configured
          retrieval and analysis pipeline. Ask follow-up questions in Doc QnA using the same embedded
          contract text.
        </p>
      </header>

      <main className="container">
        <section className="card card-upload">
          <form onSubmit={onSubmit} className="upload-form">
            <input
              ref={fileInputRef}
              id="contract-file"
              type="file"
              accept="application/pdf,.pdf"
              className="visually-hidden"
              onChange={onFileChange}
            />

            <div
              className={`dropzone ${isDragging ? "dropzone-active" : ""} ${selectedFile ? "dropzone-filled" : ""}`}
              onDragEnter={handleDragEnter}
              onDragLeave={handleDragLeave}
              onDragOver={handleDragOver}
              onDrop={handleDrop}
              onClick={openFilePicker}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  openFilePicker();
                }
              }}
              aria-label="Drop PDF or click to choose file"
            >
              <div className="dropzone-inner">
                <span className="dropzone-icon" aria-hidden="true" />
                <p className="dropzone-title">
                  {isDragging ? "Release to upload" : "Drop PDF here"}
                </p>
                <p className="dropzone-hint">
                  or <span className="dropzone-link">browse</span> from your device
                </p>
                {selectedFile ? (
                  <p className="dropzone-file">{selectedFile.name}</p>
                ) : (
                  <p className="dropzone-format">PDF only</p>
                )}
              </div>
            </div>

            <div className="form-actions">
              <button type="submit" className="btn-primary" disabled={isLoading || !selectedFile}>
                {isLoading
                  ? analysisProgress?.step === "start"
                    ? "Starting…"
                    : `${analysisProgress?.label ?? "Working"}${analysisProgress?.current != null && analysisProgress?.total != null ? ` (${analysisProgress.current}/${analysisProgress.total})` : ""}`
                  : "Analyze contract"}
              </button>
            </div>
          </form>

          {isLoading ? (
            <div className="analysis-progress" aria-live="polite">
              <p className="analysis-current-label">
                <span className="analysis-current-title">
                  {analysisProgress?.step === "start"
                    ? "Starting analysis"
                    : (analysisProgress?.label ?? "Working")}
                </span>
                {analysisProgress?.current != null && analysisProgress?.total != null ? (
                  <span className="analysis-fraction">
                    {" "}
                    ({analysisProgress.current} / {analysisProgress.total})
                  </span>
                ) : null}
              </p>
              <ol className="analysis-steps">
                {ANALYSIS_PHASES.map((phase, i) => {
                  const activeIndex = analysisProgress ? phaseIndex(analysisProgress.step) : -1;
                  let status: "done" | "active" | "pending";
                  if (activeIndex < 0) {
                    status = "pending";
                  } else if (i < activeIndex) {
                    status = "done";
                  } else if (i === activeIndex) {
                    status = "active";
                  } else {
                    status = "pending";
                  }
                  const isIndexOrAnalyze = phase.id === "index" || phase.id === "analyze";
                  const showFraction =
                    status === "active" &&
                    isIndexOrAnalyze &&
                    analysisProgress?.current != null &&
                    analysisProgress?.total != null &&
                    analysisProgress.step === phase.id;

                  return (
                    <li
                      key={phase.id}
                      className={`analysis-step analysis-step-${status}`}
                      aria-current={status === "active" ? "step" : undefined}
                    >
                      <span className="analysis-step-marker" aria-hidden="true" />
                      <span className="analysis-step-text">{phase.title}</span>
                      {showFraction ? (
                        <span className="analysis-step-fraction">
                          {analysisProgress.current} / {analysisProgress.total}
                        </span>
                      ) : null}
                    </li>
                  );
                })}
              </ol>
            </div>
          ) : null}

          {error ? <p className="error">{error}</p> : null}
        </section>

        {result ? (
          <>
            <section className="card card-results">
              <div className="results-header">
                <h2 className="results-title">Extracted clauses</h2>
                <div className="results-stats">
                  <span className="stat">
                    <span className="stat-label">Clause types</span>
                    <span className="stat-value">{result.total_clause_types}</span>
                  </span>
                  <span className="stat-divider" aria-hidden="true" />
                  <span className="stat">
                    <span className="stat-label">Spans</span>
                    <span className="stat-value">{result.total_extracted_spans}</span>
                  </span>
                </div>
              </div>

              {clauseEntries.length === 0 ? (
                <p className="results-empty">No clauses were returned for this document.</p>
              ) : (
                clauseEntries.map(([clauseType, clauses]) => (
                  <article key={clauseType} className="clause-group">
                    <h3 className="clause-type">{clauseType}</h3>
                    {clauses.map((clause, index) => (
                      <div key={`${clauseType}-${index}`} className="clause-item">
                        <p className="clause-meta">
                          <span className="clause-confidence-label">Confidence</span>
                          <span className="clause-confidence">{clause.confidence || "—"}</span>
                        </p>
                        <p className="clause-text">{clause.extracted_span || "No span available."}</p>
                      </div>
                    ))}
                  </article>
                ))
              )}
            </section>

            <section className="card card-qna" aria-labelledby="qna-heading">
              <div className="qna-header">
                <h2 id="qna-heading" className="qna-title">
                  QnA
                </h2>
                <p className="qna-lede">
                  Chat with this contract in natural language. Answers use the most relevant passages
                  from your PDF based on the same chunk embeddings built during analysis.
                </p>
              </div>

              <div className="chat-log" role="log" aria-live="polite">
                {chatMessages.length === 0 ? (
                  <p className="chat-placeholder">
                    Ask about parties, dates, obligations, termination, governing law, or any detail
                    covered in the document.
                  </p>
                ) : (
                  chatMessages.map((message, index) => (
                    <div
                      key={`${message.role}-${index}`}
                      className={
                        message.role === "user" ? "chat-bubble chat-bubble-user" : "chat-bubble chat-bubble-assistant"
                      }
                    >
                      <span className="chat-bubble-label">
                        {message.role === "user" ? "You" : "LexEye"}
                      </span>
                      <p className="chat-bubble-text">{message.content}</p>
                    </div>
                  ))
                )}
                {chatLoading ? (
                  <p className="chat-thinking" aria-busy="true">
                    Thinking…
                  </p>
                ) : null}
              </div>

              <div className="chat-composer">
                <textarea
                  className="chat-input"
                  rows={3}
                  placeholder="Type a question… (Enter to send, Shift+Enter for newline)"
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  onKeyDown={onChatKeyDown}
                  disabled={chatLoading}
                  aria-label="Question about the contract"
                />
                <button
                  type="button"
                  className="btn-primary chat-send"
                  onClick={() => void sendChatMessage()}
                  disabled={chatLoading || !chatInput.trim()}
                >
                  {chatLoading ? "Sending…" : "Send"}
                </button>
              </div>
              <div ref={chatEndRef} className="chat-scroll-anchor" aria-hidden="true" />
            </section>
          </>
        ) : null}
      </main>
    </div>
  );
}
