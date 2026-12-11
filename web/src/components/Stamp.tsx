// The rubber stamp that lands on a photo when a piece sells. Static on pieces
// that were already sold; animated only when this shopper just bought it.

export function SoldStamp({ animate = false, small = false }: { animate?: boolean; small?: boolean }) {
  return (
    <div className="pointer-events-none absolute inset-0 flex items-center justify-center" aria-hidden>
      <span
        className={`stamp ${animate ? "stamp-animate" : ""} rounded-md border-stamp font-black tracking-[0.12em] text-stamp/90 ${
          small ? "border-[3px] px-2 py-0.5 text-lg" : "border-[5px] px-4 py-1 text-4xl"
        }`}
        style={{ textShadow: "0 0 1px rgba(194,54,47,.5)" }}
      >
        SOLD
      </span>
    </div>
  );
}
