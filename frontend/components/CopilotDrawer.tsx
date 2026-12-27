"use client";

import React, { useEffect, useRef, useState } from "react";
import { Send, Sparkles, Loader2, Bot, User } from "lucide-react";

interface Message {
  id?: number;
  role: string;
  content: string;
  created_at?: string;
}

interface Props {
  messages: Message[];
  sending: boolean;
  onSend: (msg: string) => void;
  disabled?: boolean;
}

const QUICK_PROMPTS = [
  "Why not this creator?",
  "Cut the budget to ₹6,00,000.",
  "Increase our focus on smaller creators.",
  "Remove creators with suspicious engagement.",
  "Prioritize reach over engagement.",
  "Show me a lower-risk alternative.",
];

function renderSimpleMarkdown(text: string) {
  // Clean bold + italic + bullet formatting without raw HTML injection
  const lines = text.split("\n");
  return lines.map((line, i) => {
    const parts = line.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g).map((seg, j) => {
      if (seg.startsWith("**") && seg.endsWith("**")) {
        return (
          <strong key={j} className="font-semibold text-slate-900 dark:text-white">
            {seg.slice(2, -2)}
          </strong>
        );
      }
      if (seg.startsWith("*") && seg.endsWith("*") && seg.length > 2) {
        return (
          <em key={j} className="italic opacity-90">
            {seg.slice(1, -1)}
          </em>
        );
      }
      return <React.Fragment key={j}>{seg}</React.Fragment>;
    });
    if (line.startsWith("- ")) {
      return (
        <div key={i} className="flex gap-1.5 pl-1 my-0.5">
          <span className="text-teal-500">•</span>
          <span>{parts.slice(0)}</span>
        </div>
      );
    }
    return line.trim() === "" ? <div key={i} className="h-1.5" /> : <p key={i}>{parts}</p>;
  });
}

export function CopilotDrawer({ messages, sending, onSend, disabled }: Props) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, sending]);

  const submit = (text?: string) => {
    const val = (text ?? input).trim();
    if (!val || sending || disabled) return;
    onSend(val);
    if (!text) setInput("");
  };

  return (
    <div className="card-surface flex flex-col h-[calc(100vh-7.5rem)] sticky top-20 overflow-hidden">
      <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between bg-gradient-to-r from-teal-500/10 via-transparent to-emerald-500/5">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-teal-600 text-white flex items-center justify-center">
            <Sparkles className="w-4 h-4" />
          </div>
          <div>
            <div className="text-sm font-semibold leading-tight">AI Campaign Co-Pilot</div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              Grounded strictly in ML & agent outputs
            </div>
          </div>
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto subtle-scroll p-3.5 space-y-3">
        {messages.map((m, idx) => {
          const isUser = m.role === "user";
          return (
            <div key={m.id ?? idx} className={`flex gap-2 ${isUser ? "justify-end" : "justify-start"}`}>
              {!isUser && (
                <div className="w-6 h-6 rounded-full bg-teal-500/15 text-teal-700 dark:text-teal-300 flex items-center justify-center shrink-0 mt-0.5">
                  <Bot className="w-3.5 h-3.5" />
                </div>
              )}
              <div
                className={`rounded-2xl px-3 py-2 text-xs leading-relaxed max-w-[88%] ${
                  isUser
                    ? "bg-slate-900 text-white dark:bg-teal-600 dark:text-white rounded-br-sm"
                    : "bg-slate-100 dark:bg-slate-800/90 text-slate-700 dark:text-slate-200 rounded-bl-sm"
                }`}
              >
                {isUser ? m.content : renderSimpleMarkdown(m.content)}
              </div>
              {isUser && (
                <div className="w-6 h-6 rounded-full bg-slate-200 dark:bg-slate-700 flex items-center justify-center shrink-0 mt-0.5">
                  <User className="w-3.5 h-3.5" />
                </div>
              )}
            </div>
          );
        })}
        {sending && (
          <div className="flex items-center gap-2 text-xs text-slate-500 pl-8">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-teal-600" />
            Recalculating with ML agents & HiGHS optimizer…
          </div>
        )}
        <div ref={endRef} />
      </div>

      {/* Quick Prompts */}
      <div className="px-3 py-2 border-t border-slate-200/70 dark:border-slate-800/70 flex flex-wrap gap-1.5 bg-slate-50/60 dark:bg-slate-900/60">
        {QUICK_PROMPTS.slice(0, 4).map((q) => (
          <button
            key={q}
            onClick={() => submit(q)}
            disabled={sending || disabled}
            className="text-[10.5px] px-2.5 py-1 rounded-full border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 hover:border-teal-500 hover:text-teal-700 dark:hover:text-teal-300 transition disabled:opacity-50"
          >
            {q}
          </button>
        ))}
      </div>

      {/* Input */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
        className="p-3 border-t border-slate-200 dark:border-slate-800 flex items-center gap-2"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={sending || disabled}
          placeholder="Ask or change plan (e.g. Cut budget to ₹6 lakh)…"
          className="flex-1 text-xs px-3 py-2 rounded-xl bg-slate-100 dark:bg-slate-800 border border-transparent focus:border-teal-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={sending || disabled || !input.trim()}
          className="p-2 rounded-xl bg-teal-600 text-white hover:bg-teal-700 disabled:opacity-40 transition"
          aria-label="Send message"
        >
          <Send className="w-4 h-4" />
        </button>
      </form>
    </div>
  );
}
