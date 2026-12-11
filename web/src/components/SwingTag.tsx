// A kraft swing tag, the way thrift shops label a one-off. The only place the
// handwriting face and the tag colour appear.

export function SwingTag({ lines, sold }: { lines: string[]; sold: boolean }) {
  return (
    <div className="relative w-56 select-none" aria-hidden>
      {/* string */}
      <svg className="absolute -left-10 -top-6 h-16 w-20 text-mute/60" viewBox="0 0 80 64" fill="none">
        <path d="M2 4 C 30 8, 40 40, 66 46" stroke="currentColor" strokeWidth="1.4" />
      </svg>
      <div
        className="relative rotate-[3deg] bg-tag px-6 pb-5 pt-7 text-ink shadow-[1px_2px_0_rgba(31,42,68,.18)]"
        style={{ clipPath: "polygon(18% 0, 82% 0, 100% 16%, 100% 100%, 0 100%, 0 16%)" }}
      >
        <span className="absolute left-1/2 top-3 h-3 w-3 -translate-x-1/2 rounded-full border-2 border-ink/30 bg-paper" />
        <p className="font-hand text-[1.9rem] leading-none">{sold ? "gone" : "the only one"}</p>
        <div className="mt-2 space-y-0.5 font-hand text-xl leading-tight text-ink/80">
          {lines.filter(Boolean).map((l) => (
            <p key={l}>{l}</p>
          ))}
        </div>
      </div>
    </div>
  );
}
