"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useRef, useState } from "react";
import { setSearchPhoto } from "@/lib/photo";

export function SearchBar({ size = "md" }: { size?: "md" | "lg" }) {
  const router = useRouter();
  const params = useSearchParams();
  const urlQ = params.get("q") ?? "";
  const [q, setQ] = useState(urlQ);
  const [shownQ, setShownQ] = useState(urlQ);
  const fileRef = useRef<HTMLInputElement>(null);

  // Keep the box in step with the URL (back button, category links) without
  // an effect: adjust state during render when the URL's query changes.
  if (urlQ !== shownQ) {
    setShownQ(urlQ);
    setQ(urlQ);
  }

  function submit(e: React.FormEvent) {
    e.preventDefault();
    const text = q.trim();
    if (text) router.push(`/search?q=${encodeURIComponent(text)}`);
  }

  function pickPhoto(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setSearchPhoto(file);
    e.target.value = "";
    router.push(`/search?photo=${Date.now()}`);
  }

  const big = size === "lg";
  return (
    <form role="search" onSubmit={submit} className="flex w-full items-stretch gap-2">
      <label className="sr-only" htmlFor={`q-${size}`}>
        Search the shop
      </label>
      <div
        className={`flex flex-1 items-center rounded-full border border-ink/25 bg-card focus-within:border-thread ${
          big ? "h-14 pl-6 pr-2" : "h-11 pl-5 pr-1.5"
        }`}
      >
        <input
          id={`q-${size}`}
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder={big ? "Try “red dress for women” or “puma sneakers”" : "Search pieces"}
          className={`min-w-0 flex-1 bg-transparent outline-none placeholder:text-mute/70 ${big ? "text-lg" : "text-base"}`}
          autoComplete="off"
          spellCheck={false}
        />
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          className="flex shrink-0 items-center gap-1.5 rounded-full px-3 py-1.5 text-sm text-mute hover:bg-paper hover:text-ink"
          title="Search with a photo"
        >
          <CameraIcon />
          <span className={big ? "" : "sr-only sm:not-sr-only"}>Photo</span>
        </button>
        <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={pickPhoto} />
      </div>
      <button
        type="submit"
        className={`shrink-0 rounded-full bg-thread px-5 font-medium text-white hover:bg-thread-dark ${big ? "text-lg" : ""}`}
      >
        Search
      </button>
    </form>
  );
}

function CameraIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
      <path d="M4 8h3l2-3h6l2 3h3v11H4z" strokeLinejoin="round" />
      <circle cx="12" cy="13" r="3.5" />
    </svg>
  );
}
