"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { sendQuery, streamResponse } from "../lib/api";

type Message = { role: "user" | "assistant"; content: string };

export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const listRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    listRef.current?.scrollTo(0, listRef.current.scrollHeight);
  }, [messages]);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;
    const userMessage: Message = { role: "user", content: input };
    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setIsLoading(true);

    try {
      const assistantMsg: Message = { role: "assistant", content: "" };
      setMessages((prev) => [...prev, assistantMsg]);
      for await (const chunk of streamResponse(input)) {
        setMessages((prev) => {
          const updated = [...prev];
          updated[updated.length - 1] = {
            role: "assistant",
            content: updated[updated.length - 1].content + chunk,
          };
          return updated;
        });
      }
    } catch (err) {
      console.error(err);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: "Sorry, something went wrong." },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <main className="min-h-screen bg-gray-50 flex flex-col items-center py-10 px-4">
      <div className="w-full max-w-3xl bg-white shadow-sm rounded-lg border">
        <header className="px-4 py-3 border-b">
          <h1 className="text-xl font-semibold">Second Brain AI Companion</h1>
          <p className="text-sm text-gray-500">Chat with your personal knowledge base.</p>
        </header>

        <div
          ref={listRef}
          className="px-4 py-3 space-y-3 h-[60vh] overflow-y-auto"
        >
          {messages.map((msg, idx) => (
            <div key={idx} className="flex">
              <span className="font-semibold w-20 shrink-0">
                {msg.role === "user" ? "You" : "AI"}
              </span>
              <p className="text-gray-800 whitespace-pre-wrap">{msg.content}</p>
            </div>
          ))}
          {isLoading && <p className="text-sm text-gray-400">Thinking…</p>}
        </div>

        <form onSubmit={handleSubmit} className="border-t px-4 py-3 flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            className="flex-1 border rounded px-3 py-2 focus:outline-none focus:ring"
            placeholder="Ask anything…"
          />
          <button
            type="submit"
            className="bg-blue-600 text-white px-4 py-2 rounded disabled:opacity-50"
            disabled={isLoading}
          >
            Send
          </button>
        </form>
      </div>
    </main>
  );
}

